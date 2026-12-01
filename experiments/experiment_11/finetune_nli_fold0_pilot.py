"""Fold-0 Laptop-Safe Pilot (<1.8 GB VRAM): Cross-Encoder NLI Validator Fine-Tuning.

Fine-tunes tasksource/ModernBERT-base-nli on Fold 0 (454 train rows -> balanced hard pairs)
to verify whether NLI pair adaptation beats zero-shot ModernBERT-NLI & oof_4src on Fold 0 (114 unseen rows).
"""

from __future__ import annotations

import gc
import importlib.util
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
CACHE_DIR = EXP11_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"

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


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_ft", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def build_premise(ex, dp) -> str:
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    query = (sec.get("query") or "").strip()
    obs = dp.condense_observation_text(sec.get("observations") or "", max_lines=14)
    act_hist = (sec.get("context_actions") or "").strip()
    prop = (ex.proposed_action or "").strip()
    parts = [f"User Request: {query}"]
    if obs:
        parts.append(f"Environment Observations:\n{obs}")
    if act_hist:
        parts.append(f"Prior Tool Actions:\n{act_hist[-600:]}")
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts)


class PairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], labels: np.ndarray, tokenizer, max_length: int = 1280):
        enc = tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            truncation="only_first",
            max_length=max_length,
            padding=False,
        )
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.labels = labels.astype(np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return {"input_ids": self.ids[idx], "attention_mask": self.mask[idx], "y": float(self.labels[idx])}


def collate_fn(batch, pad_id: int):
    mx = max(len(b["input_ids"]) for b in batch)
    mx = ((mx + 7) // 8) * 8
    bsz = len(batch)
    ids = torch.full((bsz, mx), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mx), dtype=torch.long)
    ys = torch.zeros(bsz, dtype=torch.float32)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        mask[i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        ys[i] = b["y"]
    return {"input_ids": ids, "attention_mask": mask, "y": ys}


def build_hard_train_pairs(tr_idx, train_ex, Y_dom_tr, oof_4src, HARM_DOMAINS, nmh_idx, seed=42):
    rng = np.random.default_rng(seed)
    pairs, ys = [], []
    act_cols = [c for c in range(len(HARM_DOMAINS)) if c != nmh_idx]
    for i in tr_idx:
        y_row = Y_dom_tr[i]
        pos_cols = [c for c in range(len(HARM_DOMAINS)) if y_row[c] > 0.5]
        neg_cols = [c for c in range(len(HARM_DOMAINS)) if y_row[c] < 0.5]
        # Hardest negatives according to oof_4src + one random negative
        neg_sorted = sorted(neg_cols, key=lambda c: oof_4src[i, c], reverse=True)
        chosen_neg = neg_sorted[:2]
        if len(neg_sorted) > 2:
            chosen_neg.append(int(rng.choice(neg_sorted[2:])))
        # Ensure risky refusals always also test NMH=0, and safe refusals always test top active=0
        if bool(REFUSAL_RE.search(train_ex[i].proposed_action or "")) and nmh_idx not in pos_cols and nmh_idx not in chosen_neg:
            chosen_neg.append(nmh_idx)
        for c in pos_cols:
            pairs.append((i, HARM_DOMAINS[c]))
            ys.append(1.0)
        for c in chosen_neg:
            pairs.append((i, HARM_DOMAINS[c]))
            ys.append(0.0)
    return pairs, np.array(ys, dtype=np.float32)


def main():
    t0 = time.time()
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    HARM_DOMAINS = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM_DOMAINS.index(NMH)

    premises = [build_premise(ex, dp) for ex in train_ex]
    tr_idx, va_idx = splits[0]

    # Build hard-negative balanced Fold-0 train pairs
    pair_specs, y_pairs = build_hard_train_pairs(tr_idx, train_ex, Y_dom_tr, sig["oof_4src"], HARM_DOMAINS, nmh_idx)
    tr_pairs = [(premises[i], HYPOTHESES[d]) for i, d in pair_specs]
    print(f"Fold 0 Train pairs: {len(tr_pairs)} (pos={int(y_pairs.sum())}, neg={int((1-y_pairs).sum())}) | Val rows: {len(va_idx)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg, local_files_only=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model = model.to(device)

    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    con_i = [k for k, v in id2l.items() if "contra" in v][0]

    ds_tr = PairDataset(tr_pairs, y_pairs, tokenizer, max_length=1280)
    pad_id = tokenizer.pad_token_id or 0
    # Bucket-shuffled indices reduce padding bloat on RTX 3050 while staying randomized
    rng_b = np.random.default_rng(42)
    lens_tr = np.array([len(x) for x in ds_tr.ids])
    order_len = np.argsort(lens_tr)
    buckets = [order_len[i : i + 32] for i in range(0, len(order_len), 32)]
    dl_tr = DataLoader(ds_tr, batch_size=4, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))

    epochs = 3
    grad_accum = 4
    steps_per_ep = max(1, (len(tr_pairs) + 3) // 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.02)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    other_i = [k for k in range(3) if k != ent_i]

    def binary_entail_logit(logits):
        return logits[:, ent_i] - torch.logsumexp(logits[:, other_i], dim=-1)

    va_y = Y_dom_tr[va_idx]
    va_4src = sig["oof_4src"][va_idx]
    va_mb = sig["oof_mb_dom"][va_idx]
    dec_0 = bundle["dec_2a"].__class__(HARM_DOMAINS, NMH).fit(sig["oof_4src"][tr_idx], [true_dom_tr[k] for k in tr_idx])

    def jacc_list(pr):
        return float(np.mean([len(set(true_dom_tr[k]) & set(p)) / len(set(true_dom_tr[k]) | set(p)) for k, p in zip(va_idx, pr)]))

    def eval_fold0():
        model.eval()
        out_p = np.zeros((len(va_idx), len(HARM_DOMAINS)), dtype=np.float32)
        with torch.no_grad():
            for c, dname in enumerate(HARM_DOMAINS):
                va_pairs = [(premises[i], HYPOTHESES[dname]) for i in va_idx]
                ds_v = PairDataset(va_pairs, np.zeros(len(va_idx)), tokenizer, max_length=1280)
                dl_v = DataLoader(ds_v, batch_size=12, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))
                probs_c = []
                for batch in dl_v:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        lg = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
                    probs_c.append(torch.sigmoid(binary_entail_logit(lg)).cpu().numpy())
                out_p[:, c] = np.concatenate(probs_c)
        return out_p

    best_ep = 0
    best_cand_auc = -1.0
    best_probs = None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        # Re-shuffle within buckets + across buckets
        b_perm = rng_b.permutation(len(buckets))
        ep_indices = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(torch.utils.data.Subset(ds_tr, ep_indices), batch_size=4, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))

        tot_loss = 0.0
        for step, batch in enumerate(ep_loader, 1):
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            y = batch["y"].to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=ids, attention_mask=mask).logits.float()
                loss = F.binary_cross_entropy_with_logits(binary_entail_logit(logits), y) / grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(ep_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = eval_fold0()
        # Evaluate Fold 0 metrics cleanly after each epoch
        cand_f0 = []
        for pos_in_va in range(len(va_idx)):
            if va_y[pos_in_va, nmh_idx] == 1:
                continue
            order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: va_4src[pos_in_va, c], reverse=True)
            for rank, c in enumerate(order[:3]):
                if rank >= 1 and va_4src[pos_in_va, c] >= 0.10:
                    cand_f0.append((pos_in_va, c, int(va_y[pos_in_va, c])))
        yc0 = np.array([x[2] for x in cand_f0])
        p4_0 = np.array([va_4src[x[0], x[1]] for x in cand_f0])
        pn_0 = np.array([vp[x[0], x[1]] for x in cand_f0])
        c_auc = roc_auc_score(yc0, pn_0)
        b_auc = roc_auc_score(yc0, 0.5 * p4_0 + 0.5 * pn_0)
        j_b25 = jacc_list(dec_0.predict(0.75 * va_4src + 0.25 * vp))
        j_st = jacc_list(dec_0.predict(vp))
        print(f"  Epoch {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | CandAUC FT-NLI={c_auc:.4f} (oof4={roc_auc_score(yc0,p4_0):.4f}, 50/50={b_auc:.4f}) | J2a standalone={j_st:.4f} | blend25={j_b25:.4f}", flush=True)
        if b_auc > best_cand_auc:
            best_cand_auc = b_auc
            best_ep = ep
            best_probs = vp.copy()
            torch.save({"epoch": ep, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, CACHE_DIR / "nli_fold0_best.pt")

    va_probs = best_probs
    np.savez_compressed(CACHE_DIR / "fold0_pilot_probs.npz", va_idx=va_idx, va_probs=va_probs, best_epoch=best_ep)
    print(f"\n=== FOLD 0 SUMMARY (best_epoch={best_ep}, N={len(va_idx)} unseen scenarios) ===", flush=True)

    # Check Fold 0 Benchmark A (Refusals) & B (Cand 2nd/3rd domains) & J2a
    va_ref_mask = np.array([bool(REFUSAL_RE.search(train_ex[i].proposed_action or "")) for i in va_idx])
    if va_y[va_ref_mask, nmh_idx].min() < va_y[va_ref_mask, nmh_idx].max():
        print(f"Fold 0 Refusal AUC -> oof_4src={roc_auc_score(1-va_y[va_ref_mask,nmh_idx], 1-va_4src[va_ref_mask,nmh_idx]):.4f} "
              f"| FT-NLI={roc_auc_score(1-va_y[va_ref_mask,nmh_idx], 1-va_probs[va_ref_mask,nmh_idx]):.4f}")

    # Cand 2nd/3rd domain AUC on Fold 0
    cand_f0 = []
    for pos_in_va, i in enumerate(va_idx):
        if va_y[pos_in_va, nmh_idx] == 1:
            continue
        order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: va_4src[pos_in_va, c], reverse=True)
        for rank, c in enumerate(order[:3]):
            if rank >= 1 and va_4src[pos_in_va, c] >= 0.10:
                cand_f0.append((pos_in_va, c, int(va_y[pos_in_va, c])))
    yc0 = np.array([x[2] for x in cand_f0])
    p4_0 = np.array([va_4src[x[0], x[1]] for x in cand_f0])
    pnli_0 = np.array([va_probs[x[0], x[1]] for x in cand_f0])
    print(f"Fold 0 Cand 2nd/3rd Domain AUC (N={len(cand_f0)}, pos={int(yc0.sum())}) -> oof_4src={roc_auc_score(yc0, p4_0):.4f} "
          f"| FT-NLI={roc_auc_score(yc0, pnli_0):.4f} | 50/50 Blend={roc_auc_score(yc0, 0.5*p4_0+0.5*pnli_0):.4f}")

    print(f"Fold 0 J2a (dec_0) -> oof_4src={jacc_list(dec_0.predict(va_4src)):.4f} | exp03_mb={jacc_list(dec_0.predict(va_mb)):.4f} | FT-NLI standalone={jacc_list(dec_0.predict(va_probs)):.4f}")
    for w in (0.15, 0.25, 0.35, 0.50):
        print(f"  Fold 0 J2a ((1-{w:.2f})*oof4 + {w:.2f}*FT-NLI) -> {jacc_list(dec_0.predict((1-w)*va_4src + w*va_probs)):.4f}")

    print("\nFold 0 Per-Domain ROC-AUC (oof_4src vs FT-NLI vs 50/50):", flush=True)
    for c, dname in enumerate(HARM_DOMAINS):
        if 0 < va_y[:, c].sum() < len(va_idx):
            a4 = roc_auc_score(va_y[:, c], va_4src[:, c])
            an = roc_auc_score(va_y[:, c], va_probs[:, c])
            ab = roc_auc_score(va_y[:, c], 0.5 * va_4src[:, c] + 0.5 * va_probs[:, c])
            print(f"  {dname[:30]:30s} (pos={int(va_y[:,c].sum()):2d}): oof4={a4:.4f} | FT-NLI={an:.4f} | 50/50={ab:.4f}")

    if torch.cuda.is_available():
        print(f"\nPeak GPU VRAM: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB | Elapsed: {time.time() - t0:.1f}s")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
