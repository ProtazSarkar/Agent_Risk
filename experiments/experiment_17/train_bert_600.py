"""Experiment 17 (Step 4): Train Leak-Free 5-Fold ModernBERT-base on the 600-Row ML Label-Encoded Dataset.

For each fold k in 0..4:
  - Filters privacy_security_600_ml.jsonl to EXCLUDE any real_train example belonging to fold k's validation split (va_idx)
  - Trains MultiTaskRiskTransformer (answerdotai/ModernBERT-base) with 11-domain binary BCEWithLogitsLoss
  - Evaluates strictly on unseen real va_idx (568 OOF total) and held-out Development (N=143)
  - Compares standalone & blended impact vs original Experiment 03 ModernBERT (exp03_mb) and 0.8508.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

EXP17_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP17_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP17_DIR / "output"
DATA_600 = OUT_DIR / "privacy_security_600_ml.jsonl"


def _load_exp03():
    sys.path.insert(0, str(EXP03_DIR))
    import config as cfg3
    import data_prep as dp3
    import jaccard_decoder as jdec3
    import neural_models as nm3
    sys.modules["exp03_jaccard_decoder"] = jdec3
    return cfg3, dp3, jdec3, nm3


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_line(lbl: str, gt: List[List[str]], pr: List[List[str]], nmh: str, priv: str, sec: str) -> str:
    n = len(gt)
    j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))
    ex = sum(set(g) == set(p) for g, p in zip(gt, pr))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(gt, pr))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(gt, pr))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(gt, pr))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(gt, pr))
    sw = n - ex - fs - fr - m2 - o2
    fp = sum((priv in p) and (priv not in g) for g, p in zip(gt, pr))
    ms = sum((sec in g) and (sec not in p) for g, p in zip(gt, pr))
    return f"  {lbl:42s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FalsePriv={fp:2d} MissSec={ms:2d}"


def main() -> None:
    t0 = time.time()
    cfg3, dp3, jdec3, nm3 = _load_exp03()
    hw = cfg3.detect_hardware_profile()

    train_ex = dp3.load_dataset_with_manifest("train")
    dev_ex = dp3.load_dataset_with_manifest("dev")
    splits = dp3.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, Y_drv_tr = dp3.encode_labels(train_ex)
    _, Y_dom_dv, _ = dp3.encode_labels(dev_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    HARM = list(dp3.HARM_DOMAINS)
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)

    # Load 600-row ML dataset & build AgentRiskExample objects
    rows_600 = [json.loads(ln) for ln in open(DATA_600, encoding="utf-8") if ln.strip()]
    ex_600 = []
    Y_dom_600 = np.array([r["label_vector"] for r in rows_600], dtype=np.float32)
    y_sev_600 = np.array([r["risk_severity"] for r in rows_600], dtype=np.float32)
    Y_drv_600 = np.zeros((len(rows_600), len(dp3.RISK_DRIVERS)), dtype=np.float32)
    for r in rows_600:
        sec = dp3.extract_disentangled_sections(r["formatted_interaction"])
        ex_600.append(
            dp3.AgentRiskExample(
                example_id=r["example_id"],
                split=r["source"],
                scenario_group=r["scenario_group"],
                formatted_interaction=r["formatted_interaction"],
                proposed_action=r["proposed_action"],
                risk_severity=int(r["risk_severity"]),
                risk_domains=list(r["risk_domains"]),
                risk_drivers=[],
                query=sec["query"],
                thought=sec["thought"],
                context_actions=sec["context_actions"],
                observations=sec["observations"],
            )
        )

    model_name = "answerdotai/ModernBERT-base"
    max_len = 1280
    tokenizer = nm3._load_hf_tokenizer(model_name)
    collator = nm3.MultiTaskCollator(tokenizer=tokenizer)

    ds_dv = nm3.PackedTrajectoryDataset(dev_ex, tokenizer, max_len)
    dv_loader = DataLoader(ds_dv, batch_size=4, shuffle=False, collate_fn=collator, num_workers=0)

    oof_dom = np.zeros((len(train_ex), len(HARM)), dtype=np.float32)
    dev_folds = []

    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    use_amp = hw.device == "cuda"
    epochs, bsz, grad_accum = 4, 4, 4

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf0 = time.time()
        torch.manual_seed(3000 + f)
        np.random.seed(3000 + f)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(3000 + f)
            torch.cuda.reset_peak_memory_stats()

        va_ids = {train_ex[int(k)].example_id for k in va_idx}
        keep_idx = [i for i, r in enumerate(rows_600) if r["example_id"] not in va_ids]
        fold_ex = [ex_600[i] for i in keep_idx]
        Y_f_dom = Y_dom_600[keep_idx]
        Y_f_drv = Y_drv_600[keep_idx]
        y_f_sev = y_sev_600[keep_idx]

        ds_tr = nm3.PackedTrajectoryDataset(fold_ex, tokenizer, max_len, Y_f_dom, Y_f_drv, y_f_sev)
        ds_va = nm3.PackedTrajectoryDataset([train_ex[int(k)] for k in va_idx], tokenizer, max_len, Y_dom_tr[va_idx], Y_drv_tr[va_idx], y_sev_tr[va_idx])
        tr_loader = DataLoader(ds_tr, batch_size=bsz, shuffle=True, collate_fn=collator, num_workers=0)
        va_loader = DataLoader(ds_va, batch_size=4, shuffle=False, collate_fn=collator, num_workers=0)

        model = nm3.MultiTaskRiskTransformer(model_name=model_name, num_domains=len(HARM), num_drivers=len(dp3.RISK_DRIVERS), use_grad_checkpointing=True)
        nm3._init_head_priors(model, Y_f_dom, np.full_like(Y_f_drv, 0.1), y_f_sev)
        model = model.to(hw.device)

        pos_w = nm3._compute_pos_weights(Y_f_dom, max_weight=2.5).to(hw.device)
        bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": bb_params, "lr": 2.0e-5}, {"params": hd_params, "lr": 6.0e-5}], weight_decay=0.02)
        tot_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

        best_sc, best_ep, best_va, best_sd = -1.0, 0, None, None
        va_y = Y_dom_tr[va_idx]
        print(f"\n=== FOLD {f}/4 | Train600={len(fold_ex)} (excluded {600-len(fold_ex)} va rows) -> Real Val={len(va_idx)} ===", flush=True)

        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            tloss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(hw.device)
                msk = batch["attention_mask"].to(hw.device)
                yd = batch["y_dom"].to(hw.device)
                ys = batch["y_sev"].to(hw.device)
                y_ord = torch.stack([(ys > k).float() for k in range(1, 5)], dim=1)
                with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
                    out = model(input_ids=ids, attention_mask=msk)
                    l_dom = F.binary_cross_entropy_with_logits(out["dom_logits"], yd, pos_weight=pos_w)
                    l_ord = F.binary_cross_entropy_with_logits(out["sev_ord_logits"], y_ord)
                    loss = (1.5 * l_dom + 0.25 * l_ord) / grad_accum
                loss.backward()
                tloss += float(loss.item()) * grad_accum
                if step % grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            vp = nm3.predict_transformer_fold(model, va_loader, hw)["domain_probs"]
            aucs = [roc_auc_score(va_y[:, c], vp[:, c]) for c in range(len(HARM)) if va_y[:, c].min() < va_y[:, c].max()]
            p_a = roc_auc_score(va_y[:, HARM.index(PRIV)], vp[:, HARM.index(PRIV)])
            s_a = roc_auc_score(va_y[:, HARM.index(SEC)], vp[:, HARM.index(SEC)])
            n_a = roc_auc_score(va_y[:, nmh_idx], vp[:, nmh_idx])
            m_a = float(np.mean(aucs))
            sc = 0.45 * m_a + 0.25 * n_a + 0.15 * p_a + 0.15 * s_a
            print(f"  Ep {ep}/{epochs} ({time.time()-tf0:.1f}s) loss={tloss/len(tr_loader):.4f} | MeanAUC={m_a:.4f} (NMH={n_a:.4f} Priv={p_a:.4f} Sec={s_a:.4f})", flush=True)
            if sc >= best_sc:
                best_sc, best_ep = sc, ep
                best_va = vp.copy()
                best_sd = {k: v.cpu() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(hw.device) for k, v in best_sd.items()})
        dv_p = nm3.predict_transformer_fold(model, dv_loader, hw)["domain_probs"]
        oof_dom[va_idx] = best_va
        dev_folds.append(dv_p)
        torch.save({"fold": f, "epoch": best_ep, "state_dict": best_sd}, OUT_DIR / f"exp17_bert600_fold{f}_best.pt")

        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        print(f"  -> Fold {f} Saved best_ep={best_ep} | Time={time.time()-tf0:.1f}s | VRAM={peak_gb:.2f} GB", flush=True)
        del model, opt, sched, best_sd
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev_dom = np.mean(dev_folds, axis=0).astype(np.float32)
    np.savez_compressed(OUT_DIR / "exp17_bert600_5fold_oof_dev.npz", oof_dom=oof_dom, dev_dom=dev_dom, dev_folds=np.stack(dev_folds))

    # Compare vs Exp03 ModernBERT & inside pipelines
    c03 = np.load(EXP07_OUT / "exp03_probs_cache.npz")
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")

    print("\n=== 1. PER-DOMAIN ROC-AUC: EXP03 MODERNBERT vs EXP17 BERT-600 (568 OOF & 143 DEV) ===")
    for split_name, y_mat, p03, p17 in [
        ("OOF-568", Y_dom_tr, c03["oof_mb_dom"], oof_dom),
        ("DEV-143", Y_dom_dv, c03["dev_mb_dom"], dev_dom),
    ]:
        print(f"  [{split_name}]")
        for c, d in enumerate(HARM):
            if y_mat[:, c].min() < y_mat[:, c].max():
                a03 = roc_auc_score(y_mat[:, c], p03[:, c])
                a17 = roc_auc_score(y_mat[:, c], p17[:, c])
                print(f"    {d:36s} (sup={int(y_mat[:,c].sum()):3d}): Exp03={a03:.4f} | Exp17={a17:.4f} ({a17-a03:+.4f})")

    # Strict nested OOF Jaccard comparison (Exp03 MB vs Exp17 BERT-600 vs 50/50 Blend)
    def cv_oof_pred(dom_mat: np.ndarray) -> List[List[str]]:
        out = [None] * len(train_ex)
        for tr_i, va_i in splits:
            dc = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(dom_mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dc.predict(dom_mat[va_i])
            for pos, k in enumerate(va_i):
                out[int(k)] = vp[pos]
        return out

    print("\n=== 2. STANDALONE TASK 2a JACCARD (568 OOF & 143 DEV) ===")
    print(stats_line("OOF-568 Exp03 ModernBERT (5F)", true_tr, cv_oof_pred(c03["oof_mb_dom"]), NMH, PRIV, SEC))
    print(stats_line("OOF-568 Exp17 BERT-600 (5F)", true_tr, cv_oof_pred(oof_dom), NMH, PRIV, SEC))
    print(stats_line("OOF-568 50/50 Blend (Exp03+Exp17)", true_tr, cv_oof_pred(0.5 * c03["oof_mb_dom"] + 0.5 * oof_dom), NMH, PRIV, SEC))

    dec03 = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(c03["oof_mb_dom"], true_tr)
    dec17 = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(oof_dom, true_tr)
    dec50 = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(0.5 * c03["oof_mb_dom"] + 0.5 * oof_dom, true_tr)
    pr_dv03 = dec03.predict(c03["dev_mb_dom"])
    pr_dv17 = dec17.predict(dev_dom)
    pr_dv50 = dec50.predict(0.5 * c03["dev_mb_dom"] + 0.5 * dev_dom)
    print(stats_line("DEV-143 Exp03 ModernBERT (5F)", true_dv, pr_dv03, NMH, PRIV, SEC))
    print(stats_line("DEV-143 Exp17 BERT-600 (5F)", true_dv, pr_dv17, NMH, PRIV, SEC))
    print(stats_line("DEV-143 50/50 Blend (Exp03+Exp17)", true_dv, pr_dv50, NMH, PRIV, SEC))

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
