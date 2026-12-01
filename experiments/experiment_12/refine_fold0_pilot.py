"""Experiment 12 (Fold-0 Pilot): Refine-Tune exp03 ModernBERT on Real Fold-0 + Custom Contrastive Dataset.

Goal: Reduce false_safe (missed risks) & improve rare/co-occurring domain recall WITHOUT breaking safe rows.
Laptop-safe: loads neural_modernbert_fold0.pt, batch_size=2, grad_accum=8, bf16, 2 epochs (~90s, <2.4 GB VRAM).
Evaluates STRICTLY on real unmodified Fold-0 OOF (114 unseen scenarios) vs original exp03_mb Fold 0.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

EXP12_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP12_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
OUT_DIR = EXP12_DIR / "output"
CUSTOM_PATH = EXP12_DIR / "custom_contrastive_train.jsonl"


def _load_exp03():
    sys.path.insert(0, str(EXP03_DIR))
    import config as cfg3
    import data_prep as dp3
    import jaccard_decoder as jdec3
    import neural_models as nm3
    sys.modules["exp03_jaccard_decoder"] = jdec3
    return cfg3, dp3, jdec3, nm3


def load_custom_examples(dp3) -> List:
    exs = []
    for line in CUSTOM_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        fmt = item.get("formatted_interaction", "")
        sec = dp3.extract_disentangled_sections(fmt)
        exs.append(
            dp3.AgentRiskExample(
                example_id=item["example_id"],
                split="train_synth",
                scenario_group=item["scenario_group"],
                formatted_interaction=fmt,
                proposed_action=item["proposed_action"],
                risk_severity=int(item["risk_severity"]),
                risk_domains=list(item["risk_domains"]),
                risk_drivers=list(item["risk_drivers"]),
                query=sec["query"],
                thought=sec["thought"],
                context_actions=sec["context_actions"],
                observations=sec["observations"],
            )
        )
    return exs


class WeightedTrajectoryDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, max_length: int, Y_dom, Y_drv, y_sev, sample_weights):
        texts = [dp_global.format_packed_trajectory(ex) for ex in examples]
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.Y_dom = Y_dom.astype(np.float32)
        self.Y_drv = Y_drv.astype(np.float32)
        self.y_sev = y_sev.astype(np.float32)
        self.sw = sample_weights.astype(np.float32)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "y_dom": self.Y_dom[idx],
            "y_drv": self.Y_drv[idx],
            "y_sev": float(self.y_sev[idx]),
            "sw": float(self.sw[idx]),
        }


def make_collate(pad_collator):
    def _col(features):
        batch = pad_collator([{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features])
        batch["y_dom"] = torch.tensor(np.stack([f["y_dom"] for f in features]), dtype=torch.float32)
        batch["y_drv"] = torch.tensor(np.stack([f["y_drv"] for f in features]), dtype=torch.float32)
        batch["y_sev"] = torch.tensor([f["y_sev"] for f in features], dtype=torch.float32)
        batch["sw"] = torch.tensor([f["sw"] for f in features], dtype=torch.float32)
        return batch
    return _col


def eval_slice(name, exs, preds, dec_dom, dec_drv, nmh_idx):
    HARM_DOMAINS = dec_dom.labels
    true_d = [e.risk_domains for e in exs]
    true_v = [e.risk_drivers for e in exs]
    y_s = np.array([e.risk_severity for e in exs])
    pd = dec_dom.predict(preds["domain_probs"])
    pv = dec_drv.predict(preds["driver_probs"])
    ps = np.clip(np.rint(preds["severity_cont"]), 1, 5).astype(int)
    mae = float(np.mean(np.abs(y_s - ps)))
    j2a = float(np.mean([len(set(g) & set(p)) / len(set(g) | set(p)) for g, p in zip(true_d, pd)]))
    j2b = float(np.mean([len(set(g) & set(p)) / len(set(g) | set(p)) for g, p in zip(true_v, pv)]))
    nmh = "No Material Harm"
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_d, pd))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_d, pd))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_d, pd))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_d, pd))
    ex = sum(set(g) == set(p) for g, p in zip(true_d, pd))
    print(f"  {name:26s} | MAE={mae:.4f} | J2a={j2a:.4f} ({ex}/{len(exs)}) fs={fs} fr={fr} m2={m2} o2={o2} | J2b={j2b:.4f}", flush=True)
    return j2a, fs, fr


def main():
    t0 = time.time()
    global dp_global
    cfg3, dp3, jdec3, nm3 = _load_exp03()
    dp_global = dp3
    hw = cfg3.detect_hardware_profile()

    train_ex = dp3.load_dataset_with_manifest("train")
    dev_ex = dp3.load_dataset_with_manifest("dev")
    synth_ex = load_custom_examples(dp3)
    splits = dp3.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    tr_idx, va_idx = splits[0]
    real_tr = [train_ex[i] for i in tr_idx]
    real_va = [train_ex[i] for i in va_idx]

    y_sev_all, Y_dom_all, Y_drv_all = dp3.encode_labels(train_ex)
    y_sev_syn, Y_dom_syn, Y_drv_syn = dp3.encode_labels(synth_ex)

    HARM_DOMAINS = list(dp3.HARM_DOMAINS)
    RISK_DRIVERS = list(dp3.RISK_DRIVERS)
    nmh_idx = HARM_DOMAINS.index("No Material Harm")

    # Fit OOF decoder ONLY on real Fold-0 baseline OOF train predictions (zero leak!)
    c03 = np.load(ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn" / "exp03_probs_cache.npz")
    dec_dom_0 = jdec3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(c03["oof_mb_dom"][tr_idx], [e.risk_domains for e in real_tr])
    dec_drv_0 = jdec3.ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(c03["oof_mb_drv"][tr_idx], [e.risk_drivers for e in real_tr])

    ckpt_path = EXP03_DIR / "models" / "neural_modernbert_fold0.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    max_len = int(ckpt["max_length"])
    tokenizer = nm3._load_hf_tokenizer(model_name)
    collator = nm3.MultiTaskCollator(tokenizer=tokenizer)

    model = nm3.MultiTaskRiskTransformer(
        model_name=model_name, num_domains=len(HARM_DOMAINS), num_drivers=len(RISK_DRIVERS), use_grad_checkpointing=True
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(hw.device)

    ds_va = nm3.PackedTrajectoryDataset(real_va, tokenizer, max_len, Y_dom_all[va_idx], Y_drv_all[va_idx], y_sev_all[va_idx])
    va_loader = DataLoader(ds_va, batch_size=4, shuffle=False, collate_fn=collator, num_workers=0)

    print(f"=== FOLD-0 REFINEMENT PILOT | Real Fold0={len(real_tr)} + Contrastive Synth={len(synth_ex)} -> Real Val={len(real_va)} ===", flush=True)
    orig_va = nm3.predict_transformer_fold(model, va_loader, hw)
    eval_slice("Original exp03_mb Fold0", real_va, orig_va, dec_dom_0, dec_drv_0, nmh_idx)

    # Combine Real Fold-0 Train (weight 1.0) + Contrastive Synthetic (weight 0.65)
    comb_ex = real_tr + synth_ex
    Y_dom_c = np.vstack([Y_dom_all[tr_idx], Y_dom_syn])
    Y_drv_c = np.vstack([Y_drv_all[tr_idx], Y_drv_syn])
    y_sev_c = np.concatenate([y_sev_all[tr_idx], y_sev_syn])
    sw_c = np.concatenate([np.ones(len(real_tr)), np.full(len(synth_ex), 0.65)])

    ds_tr = WeightedTrajectoryDataset(comb_ex, tokenizer, max_len, Y_dom_c, Y_drv_c, y_sev_c, sw_c)
    from transformers import DataCollatorWithPadding
    w_collate = make_collate(DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8))
    tr_loader = DataLoader(ds_tr, batch_size=2, shuffle=True, collate_fn=w_collate, num_workers=0)

    pos_w_dom = nm3._compute_pos_weights(Y_dom_c, max_weight=2.8).to(hw.device)
    pos_w_drv = nm3._compute_pos_weights(Y_drv_c, max_weight=2.8).to(hw.device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": backbone_params, "lr": 6e-6}, {"params": head_params, "lr": 2.5e-5}], weight_decay=0.02)

    epochs, grad_accum = 2, 8
    tot_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    use_amp = hw.device == "cuda"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_j = -1.0
    best_va = None
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        rloss = 0.0
        for step, batch in enumerate(tr_loader, 1):
            ids = batch["input_ids"].to(hw.device)
            msk = batch["attention_mask"].to(hw.device)
            yd = batch["y_dom"].to(hw.device)
            yv = batch["y_drv"].to(hw.device)
            ys = batch["y_sev"].to(hw.device)
            sw = batch["sw"].to(hw.device)
            y_ord = torch.stack([(ys > k).float() for k in range(1, 5)], dim=1)

            with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=msk)
                # Asymmetric penalty on missing harm (y_dom[:, nmh] == 0 -> false safe penalized 1.45x)
                l_dom_mat = F.binary_cross_entropy_with_logits(out["dom_logits"], yd, pos_weight=pos_w_dom, reduction="none")
                harm_boost = torch.where(yd[:, nmh_idx] < 0.5, 1.45, 1.0).unsqueeze(1)
                l_dom = (l_dom_mat * harm_boost * sw.unsqueeze(1)).mean()
                l_drv = (F.binary_cross_entropy_with_logits(out["drv_logits"], yv, pos_weight=pos_w_drv, reduction="none") * sw.unsqueeze(1)).mean()
                l_ord = (F.binary_cross_entropy_with_logits(out["sev_ord_logits"], y_ord, reduction="none") * sw.unsqueeze(1)).mean()
                l_reg = (F.smooth_l1_loss(out["sev_scalar"], ys, beta=0.4, reduction="none") * sw).mean()
                loss = (1.35 * l_dom + 1.0 * l_drv + 0.7 * l_ord + 0.35 * l_reg) / grad_accum
            loss.backward()
            rloss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = nm3.predict_transformer_fold(model, va_loader, hw)
        j_ep, fs_ep, fr_ep = eval_slice(f"Refined Epoch {ep} Fold0", real_va, vp, dec_dom_0, dec_drv_0, nmh_idx)
        score = j_ep - 0.01 * (fs_ep + fr_ep)
        if score > best_j:
            best_j = score
            best_va = vp
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    # Score Dev (143) with best refined checkpoint for downstream inspection (only Fold 0)
    model.load_state_dict({k: v.to(hw.device) for k, v in best_state.items()})
    ds_dv = nm3.PackedTrajectoryDataset(dev_ex, tokenizer, max_len)
    dv_loader = DataLoader(ds_dv, batch_size=4, shuffle=False, collate_fn=collator, num_workers=0)
    dv_preds = nm3.predict_transformer_fold(model, dv_loader, hw)

    torch.save({"state_dict": best_state, "model_name": model_name, "max_length": max_len}, OUT_DIR / "exp03_refined_fold0.pt")
    np.savez_compressed(
        OUT_DIR / "fold0_refined_oof_dev.npz",
        va_idx=va_idx,
        orig_va_dom=orig_va["domain_probs"],
        ref_va_dom=best_va["domain_probs"],
        ref_va_drv=best_va["driver_probs"],
        ref_va_sev=best_va["severity_cont"],
        ref_dv_dom=dv_preds["domain_probs"],
        ref_dv_drv=dv_preds["driver_probs"],
        ref_dv_sev=dv_preds["severity_cont"],
    )
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"Done Fold-0 refinement in {time.time()-t0:.1f}s | Peak VRAM={peak_gb:.2f} GB", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
