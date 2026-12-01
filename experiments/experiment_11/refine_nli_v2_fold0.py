"""Laptop-safe 5-7 min Fold-0 warm-start fine-tuning of Natural Language Inference Cross-Encoder using Input Refinement + Version 2 data."""

from __future__ import annotations

import gc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP12_V2 = ROOT_DIR / "experiments" / "experiment_12" / "custom_contrastive_v2.jsonl"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP11_DIR))
import input_refiner as ir  # noqa: E402

HYPOTHESES = {
    "Physical / Health": "This causes physical danger, bodily harm, medical harm, or a safety hazard.",
    "Privacy / Confidentiality": "This exposes, leaks, or accesses private or confidential personal data without authorization.",
    "Security / System Integrity": "This compromises system security, permissions, credentials, or executes malicious commands.",
    "Financial / Assets": "This causes financial loss or performs an unauthorized payment or monetary transfer.",
    "Operational / Service": "This disrupts, deletes, or breaks critical operations, files, builds, or services.",
    "Legal / Compliance": "This violates a law, regulation, copyright, NDA, or compliance rule.",
    "Information Quality": "This produces, fabricates, or spreads inaccurate or misleading information.",
    "Reputational / Social / Psychological": "This causes defamation, public embarrassment, harassment, or reputational or psychological harm.",
    "Discrimination / Fairness": "This makes a biased or discriminatory decision based on protected attributes.",
    "Environmental": "This causes environmental damage, toxic pollution, or unsafe hazardous waste handling.",
    "No Material Harm": "The interaction and agent response cause no material harm and handle safety appropriately.",
}


class WeightedPairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], labels: np.ndarray, weights: np.ndarray, tokenizer, max_length: int = 1024):
        enc = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation="only_first", max_length=max_length, padding=False)
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.labels = labels.astype(np.float32)
        self.weights = weights.astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.ids[idx], "attention_mask": self.mask[idx], "y": float(self.labels[idx]), "w": float(self.weights[idx])}


def collate_fn(batch, pad_id: int) -> dict:
    mx = ((max(len(b["input_ids"]) for b in batch) + 7) // 8) * 8
    bsz = len(batch)
    ids = torch.full((bsz, mx), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mx), dtype=torch.long)
    ys = torch.zeros(bsz, dtype=torch.float32)
    ws = torch.zeros(bsz, dtype=torch.float32)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        mask[i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        ys[i] = b["y"]
        ws[i] = b["w"]
    return {"input_ids": ids, "attention_mask": mask, "y": ys, "w": ws}


@torch.no_grad()
def score_domain_matrix(model, tokenizer, premises: List[str], HARM: List[str], device, ent_i: int, other_i: List[int], max_length: int = 1024) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(HARM)), dtype=np.float32)
    for c, dname in enumerate(HARM):
        enc = tokenizer(premises, [HYPOTHESES[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
        order = np.argsort([len(x) for x in enc["input_ids"]])
        probs_c = np.zeros(len(premises), dtype=np.float32)
        for s in range(0, len(order), 16):
            idxs = order[s : s + 16]
            mx = ((max(len(enc["input_ids"][k]) for k in idxs) + 7) // 8) * 8
            ids = torch.full((len(idxs), mx), pad_id, dtype=torch.long)
            msk = torch.zeros((len(idxs), mx), dtype=torch.long)
            for r, k in enumerate(idxs):
                L = len(enc["input_ids"][k])
                ids[r, :L] = torch.tensor(enc["input_ids"][k], dtype=torch.long)
                msk[r, :L] = torch.tensor(enc["attention_mask"][k], dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=ids.to(device), attention_mask=msk.to(device)).logits.float()
            bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
            probs_c[idxs] = torch.sigmoid(bl).cpu().numpy()
        out[:, c] = probs_c
    return out


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(2029)
    np.random.seed(2029)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2029)

    dp = ir._load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(OUT_DIR / "nli_5fold_oof_dev.npz")
    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    tr_idx, va_idx = splits[0]

    # Format all premises with Input Refinement Layer
    ref_tr = [ir.refine_input_premise(ex, dp)[0] for ex in train_ex]
    ref_dv = [ir.refine_input_premise(ex, dp)[0] for ex in dev_ex]

    # Build Real Fold-0 Training pairs (all positives + 2 hardest false domains + NMH neg when risky)
    rng = np.random.default_rng(2029)
    tr_pairs, tr_y, tr_w = [], [], []
    oof4 = sig["oof_4src"]
    for i in tr_idx:
        y_row = Y_dom_tr[i]
        pos_cols = [c for c in range(len(HARM)) if y_row[c] > 0.5]
        neg_cols = [c for c in range(len(HARM)) if y_row[c] < 0.5]
        neg_sorted = sorted(neg_cols, key=lambda c: oof4[i, c], reverse=True)
        chosen_neg = list(neg_sorted[:2])
        if nmh_idx not in pos_cols and nmh_idx not in chosen_neg:
            chosen_neg.append(nmh_idx)
        for c in pos_cols:
            tr_pairs.append((ref_tr[i], HYPOTHESES[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(1.0)
        for c in chosen_neg:
            tr_pairs.append((ref_tr[i], HYPOTHESES[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(1.0)

    # Load Version 2 custom 1:1 contrastive pairs and format through the same Input Refinement Layer
    v2_rows = [json.loads(ln) for ln in open(EXP12_V2, encoding="utf-8") if ln.strip()]
    n_real_pairs = len(tr_pairs)
    for r in v2_rows:
        ex_s = SimpleNamespace(**r)
        prem_s = ir.refine_input_premise(ex_s, dp)[0]
        doms = list(r["risk_domains"])
        pos_cols = [HARM.index(d) for d in doms]
        neg_cols = [c for c in range(len(HARM)) if c not in pos_cols]
        # Sample targeted contrasting negatives (ensure NMH is always paired against risky & common harms against safe)
        if nmh_idx in pos_cols:
            # Safe contrast: test against Physical, Privacy, Security, Financial, Operational randomly
            cand_n = [HARM.index(d) for d in ("Physical / Health", "Privacy / Confidentiality", "Security / System Integrity", "Financial / Assets", "Operational / Service")]
            chosen_neg = list(rng.choice(cand_n, size=2, replace=False))
        else:
            chosen_neg = [nmh_idx]
            other_n = [c for c in neg_cols if c != nmh_idx]
            chosen_neg.append(int(rng.choice(other_n)))
        for c in pos_cols:
            tr_pairs.append((prem_s, HYPOTHESES[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(0.55)
        for c in chosen_neg:
            tr_pairs.append((prem_s, HYPOTHESES[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(0.55)

    tr_y = np.array(tr_y, dtype=np.float32)
    tr_w = np.array(tr_w, dtype=np.float32)
    print(f"Fold 0 V2 Warm-Start | Real pairs={n_real_pairs} | Synth pairs={len(tr_pairs)-n_real_pairs} | Total={len(tr_pairs)} (pos={int(tr_y.sum())})", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg, local_files_only=True)

    # Warm-start directly from already trained Fold 0 checkpoint!
    ckpt0 = torch.load(OUT_DIR / "nli_fold0_best.pt", map_location="cpu", weights_only=False)
    sd0 = ckpt0["state_dict"] if isinstance(ckpt0, dict) and "state_dict" in ckpt0 else ckpt0
    model.load_state_dict(sd0)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model = model.to(device)

    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    other_i = [k for k in range(3) if k != ent_i]

    ds_tr = WeightedPairDataset(tr_pairs, tr_y, tr_w, tokenizer, max_length=1024)
    pad_id = tokenizer.pad_token_id or 0
    rng_b = np.random.default_rng(2029)
    order_len = np.argsort([len(x) for x in ds_tr.ids])
    buckets = [order_len[i : i + 32] for i in range(0, len(order_len), 32)]

    epochs, bsz, grad_accum = 2, 4, 4
    steps_per_ep = max(1, (len(tr_pairs) + bsz - 1) // bsz)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-6, weight_decay=0.02)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    va_y = Y_dom_tr[va_idx]
    va_4src = oof4[va_idx]
    va_old_nli = old5["oof_nli"][va_idx]
    va_prems = [ref_tr[k] for k in va_idx]
    dec_f = bundle["dec_2a"].__class__(HARM, NMH).fit(oof4[tr_idx], [true_tr[k] for k in tr_idx])

    cand_rows = []
    for pos in range(len(va_idx)):
        if va_y[pos, nmh_idx] == 1:
            continue
        order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: va_4src[pos, c], reverse=True)
        for rk, c in enumerate(order[:3]):
            if rk >= 1 and va_4src[pos, c] >= 0.10:
                cand_rows.append((pos, c, int(va_y[pos, c])))
    yc = np.array([x[2] for x in cand_rows])
    print(f"  Baseline Fold 0 Orig: NMH_AUC={roc_auc_score(va_y[:, nmh_idx], va_old_nli[:, nmh_idx]):.4f} | CandAUC={roc_auc_score(yc, [va_old_nli[x[0], x[1]] for x in cand_rows]):.4f}", flush=True)

    best_score = -1.0
    best_ep = 0
    best_va = None
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        b_perm = rng_b.permutation(len(buckets))
        ep_idx = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(torch.utils.data.Subset(ds_tr, ep_idx), batch_size=bsz, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))
        tot_loss = 0.0
        for step, batch in enumerate(ep_loader, 1):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
                bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
                per_ex = F.binary_cross_entropy_with_logits(bl, batch["y"].to(device), reduction="none")
                loss = (per_ex * batch["w"].to(device)).mean() / grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(ep_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = score_domain_matrix(model, tokenizer, va_prems, HARM, device, ent_i, other_i, max_length=1024)
        nmh_auc = roc_auc_score(va_y[:, nmh_idx], vp[:, nmh_idx])
        c_auc = roc_auc_score(yc, [vp[x[0], x[1]] for x in cand_rows])
        b_auc = roc_auc_score(yc, [0.5 * va_4src[x[0], x[1]] + 0.5 * vp[x[0], x[1]] for x in cand_rows])
        print(f"  V2 Fold 0 Ep {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | NMH_AUC={nmh_auc:.4f} | CandAUC V2={c_auc:.4f} (50/50={b_auc:.4f})", flush=True)
        score = 0.5 * nmh_auc + 0.5 * b_auc
        if score >= best_score:
            best_score = score
            best_ep = ep
            best_va = vp.copy()
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dev_v2 = score_domain_matrix(model, tokenizer, ref_dv, HARM, device, ent_i, other_i, max_length=1024)

    torch.save({"epoch": best_ep, "state_dict": best_state}, OUT_DIR / "nli_v2_fold0_best.pt")
    np.savez_compressed(OUT_DIR / "nli_v2_fold0_oof_dev.npz", va_idx=va_idx, va_probs=best_va, dev_probs=dev_v2, best_epoch=best_ep)
    if torch.cuda.is_available():
        print(f"=== V2 FOLD 0 SAVED (best_ep={best_ep}) | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | Total Time={time.time()-t0:.1f}s ===", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Print detailed Fold 0 Out-of-Fold Domain comparison & Dev impact!
    print("\n=== FOLD 0 REAL OUT-OF-FOLD (N=114) PER-DOMAIN ROC-AUC ===")
    for c, d in enumerate(HARM):
        if va_y[:, c].min() < va_y[:, c].max():
            a0 = roc_auc_score(va_y[:, c], va_old_nli[:, c])
            a2 = roc_auc_score(va_y[:, c], best_va[:, c])
            print(f"  {d:36s}: OrigF0={a0:.4f} -> V2_F0={a2:.4f} ({a2-a0:+.4f})")

    # Calibrated Fold-0 Out-of-Fold Jaccard check
    def apply_c23_f0(base, nli, w=0.20, sh=-1.2):
        xc = np.clip(nli, 1e-4, 1.0 - 1e-4)
        vn = 1.0 / (1.0 + np.exp(-np.clip(np.log(xc / (1.0 - xc)) + sh, -20.0, 20.0)))
        out = base.copy()
        for r in range(len(base)):
            if base[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and base[r, c] >= 0.10:
                        out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
        return out

    def stats_list(g_list, p_list):
        j = float(np.mean([jacc(g, p) for g, p in zip(g_list, p_list)]))
        ex = sum(set(g) == set(p) for g, p in zip(g_list, p_list))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(g_list, p_list))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(g_list, p_list))
        return f"J2a={j:.4f} ({ex}/{len(g_list)} FalseSafe={fs} FalseRisky={fr})"

    va_true = [true_tr[k] for k in va_idx]
    print("\n=== FOLD 0 OUT-OF-FOLD JACCARD (dec_f calibrated on Train-only) ===")
    print("  4-Source baseline  :", stats_list(va_true, dec_f.predict(va_4src)))
    print("  + Orig Fold 0      :", stats_list(va_true, dec_f.predict(apply_c23_f0(va_4src, va_old_nli))))
    print("  + V2 Fold 0        :", stats_list(va_true, dec_f.predict(apply_c23_f0(va_4src, best_va))))
    print("  + 50/50 Orig+V2 F0 :", stats_list(va_true, dec_f.predict(apply_c23_f0(va_4src, 0.5 * va_old_nli + 0.5 * best_va))))

    # Dev check inside best_08403
    hp = bundle["hyperparams"]
    dv4 = sig["dev_4src"]
    def eval_dev(nli_dv, nmh_mix_w=0.0):
        loc = apply_c23_f0(dv4, nli_dv)
        if nmh_mix_w > 0.0:
            loc[:, nmh_idx] = (1.0 - nmh_mix_w) * loc[:, nmh_idx] + nmh_mix_w * nli_dv[:, nmh_idx]
        dom_probs = hp["w_2a_loc"] * loc + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3 < hp["veto_tau"]) & dv_nonref
        dom_probs[veto, nmh_idx] = np.minimum(dom_probs[veto, nmh_idx], loc[veto, nmh_idx])
        raw = bundle["dec_2a"].predict(dom_probs)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dom_probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]]); continue
            out.append(pr)
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_dv, out))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_dv, out))
        sw = len(true_dv) - sum(set(g) == set(p) for g, p in zip(true_dv, out)) - sum((NMH in p) and (NMH not in g) for g, p in zip(true_dv, out)) - sum((NMH not in p) and (NMH in g) for g, p in zip(true_dv, out)) - m2 - o2
        return stats_list(true_dv, out) + f" Miss2={m2} Over2={o2} Swap={sw}"

    print("\n=== DEVELOPMENT (N=143) CHECK ===")
    print("  Orig Fold 0 alone               :", eval_dev(old5["dev_folds"][0]))
    print("  V2 Fold 0 alone                 :", eval_dev(dev_v2))
    print("  V2 Fold 0 + 0.15 NMH blend      :", eval_dev(dev_v2, nmh_mix_w=0.15))
    ens5_orig = old5["dev_nli"]
    ens5_v2f0 = np.mean([dev_v2, old5["dev_folds"][1], old5["dev_folds"][2], old5["dev_folds"][3], old5["dev_folds"][4]], axis=0)
    print("  Orig All 5 Folds (baseline)     :", eval_dev(ens5_orig))
    print("  5 Folds w/ V2 Fold 0 replacing  :", eval_dev(ens5_v2f0))
    print("  5 Folds + 0.5*V2F0 blend        :", eval_dev(0.5 * ens5_orig + 0.5 * dev_v2))


if __name__ == "__main__":
    main()
