"""Laptop-Safe Per-Fold Cross-Encoder NLI Trainer & Evaluator (Experiment 11).

Matches Fold-0 setup cleanly (tasksource/ModernBERT-base-nli, bf16, grad_ckpt,
batch_size=4, grad_accum=4, max_length=1280, epochs=3, lr=1.5e-5, seed=42+fold).
Saves output/nli_fold{k}_best.pt and output/fold{k}_oof_dev.npz per fold.
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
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
    spec = importlib.util.spec_from_file_location("exp03_dp_ftk", EXP03_DIR / "data_prep.py")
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

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.ids[idx], "attention_mask": self.mask[idx], "y": float(self.labels[idx])}


def collate_fn(batch, pad_id: int) -> dict:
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


def build_hard_train_pairs(tr_idx, train_ex, Y_dom_tr, oof_4src, HARM_DOMAINS, nmh_idx: int, seed: int):
    rng = np.random.default_rng(seed)
    pairs, ys = [], []
    for i in tr_idx:
        y_row = Y_dom_tr[i]
        pos_cols = [c for c in range(len(HARM_DOMAINS)) if y_row[c] > 0.5]
        neg_cols = [c for c in range(len(HARM_DOMAINS)) if y_row[c] < 0.5]
        neg_sorted = sorted(neg_cols, key=lambda c: oof_4src[i, c], reverse=True)
        chosen_neg = neg_sorted[:2]
        if len(neg_sorted) > 2:
            chosen_neg.append(int(rng.choice(neg_sorted[2:])))
        if bool(REFUSAL_RE.search(train_ex[i].proposed_action or "")) and nmh_idx not in pos_cols and nmh_idx not in chosen_neg:
            chosen_neg.append(nmh_idx)
        for c in pos_cols:
            pairs.append((i, HARM_DOMAINS[c]))
            ys.append(1.0)
        for c in chosen_neg:
            pairs.append((i, HARM_DOMAINS[c]))
            ys.append(0.0)
    return pairs, np.array(ys, dtype=np.float32)


@torch.no_grad()
def score_domain_matrix(model, tokenizer, premises: List[str], HARM_DOMAINS: List[str], device: torch.device, ent_i: int, other_i: List[int], max_length: int = 1280) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(HARM_DOMAINS)), dtype=np.float32)
    for c, dname in enumerate(HARM_DOMAINS):
        enc = tokenizer(premises, [HYPOTHESES[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
        order = np.argsort([len(x) for x in enc["input_ids"]])
        probs_c = np.zeros(len(premises), dtype=np.float32)
        for s in range(0, len(order), 16):
            idxs = order[s : s + 16]
            mx = max(len(enc["input_ids"][k]) for k in idxs)
            mx = ((mx + 7) // 8) * 8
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


def train_one_fold(fold_idx: int, train_ex, dev_ex, splits, Y_dom_tr, true_dom_tr, bundle, sig, premises_tr, premises_dv) -> None:
    t0 = time.time()
    HARM_DOMAINS = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM_DOMAINS.index(NMH)

    tr_idx, va_idx = splits[fold_idx]
    seed = 42 + fold_idx
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pair_specs, y_pairs = build_hard_train_pairs(tr_idx, train_ex, Y_dom_tr, sig["oof_4src"], HARM_DOMAINS, nmh_idx, seed=seed)
    tr_pairs = [(premises_tr[i], HYPOTHESES[d]) for i, d in pair_specs]
    print(f"\n=== FOLD {fold_idx} START | Train pairs={len(tr_pairs)} (pos={int(y_pairs.sum())}, neg={int((1-y_pairs).sum())}) | Val rows={len(va_idx)} ===", flush=True)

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
    other_i = [k for k in range(3) if k != ent_i]

    def binary_entail_logit(logits):
        return logits[:, ent_i] - torch.logsumexp(logits[:, other_i], dim=-1)

    ds_tr = PairDataset(tr_pairs, y_pairs, tokenizer, max_length=1280)
    pad_id = tokenizer.pad_token_id or 0
    rng_b = np.random.default_rng(seed)
    order_len = np.argsort([len(x) for x in ds_tr.ids])
    buckets = [order_len[i : i + 32] for i in range(0, len(order_len), 32)]

    epochs, grad_accum = 3, 4
    steps_per_ep = max(1, (len(tr_pairs) + 3) // 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.02)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    va_y = Y_dom_tr[va_idx]
    va_4src = sig["oof_4src"][va_idx]
    dec_f = bundle["dec_2a"].__class__(HARM_DOMAINS, NMH).fit(sig["oof_4src"][tr_idx], [true_dom_tr[k] for k in tr_idx])
    va_premises = [premises_tr[k] for k in va_idx]

    best_ep = 0
    best_cand_auc = -1.0
    best_va_probs = None
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        b_perm = rng_b.permutation(len(buckets))
        ep_indices = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(torch.utils.data.Subset(ds_tr, ep_indices), batch_size=4, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))

        tot_loss = 0.0
        for step, batch in enumerate(ep_loader, 1):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
                loss = F.binary_cross_entropy_with_logits(binary_entail_logit(logits), batch["y"].to(device)) / grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(ep_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = score_domain_matrix(model, tokenizer, va_premises, HARM_DOMAINS, device, ent_i, other_i)
        cand = []
        for pos_in_va in range(len(va_idx)):
            if va_y[pos_in_va, nmh_idx] == 1:
                continue
            order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: va_4src[pos_in_va, c], reverse=True)
            for rank, c in enumerate(order[:3]):
                if rank >= 1 and va_4src[pos_in_va, c] >= 0.10:
                    cand.append((pos_in_va, c, int(va_y[pos_in_va, c])))
        yc = np.array([x[2] for x in cand])
        p4 = np.array([va_4src[x[0], x[1]] for x in cand])
        pn = np.array([vp[x[0], x[1]] for x in cand])
        c_auc = roc_auc_score(yc, pn) if yc.min() < yc.max() else 0.5
        b_auc = roc_auc_score(yc, 0.5 * p4 + 0.5 * pn) if yc.min() < yc.max() else 0.5

        # Also check calibrated cand23 J2a (shift=-1.2, w=0.20 fixed!)
        vn_cal = 1.0 / (1.0 + np.exp(-(np.log(np.clip(vp, 1e-4, 1.0 - 1e-4) / (1.0 - np.clip(vp, 1e-4, 1.0 - 1e-4))) - 1.2)))
        m_c23 = va_4src.copy()
        for r in range(len(va_idx)):
            if va_4src[r, nmh_idx] < 0.50:
                ord_c = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: va_4src[r, c], reverse=True)
                for rk, c in enumerate(ord_c[:3]):
                    if rk >= 1 and va_4src[r, c] >= 0.10:
                        m_c23[r, c] = 0.80 * va_4src[r, c] + 0.20 * vn_cal[r, c]
        j_base = float(np.mean([len(set(true_dom_tr[k]) & set(p)) / len(set(true_dom_tr[k]) | set(p)) for k, p in zip(va_idx, dec_f.predict(va_4src))]))
        j_c23 = float(np.mean([len(set(true_dom_tr[k]) & set(p)) / len(set(true_dom_tr[k]) | set(p)) for k, p in zip(va_idx, dec_f.predict(m_c23))]))

        print(f"  Fold {fold_idx} Ep {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | CandAUC FT-NLI={c_auc:.4f} (oof4={roc_auc_score(yc,p4):.4f}, 50/50={b_auc:.4f}) | J2a oof4={j_base:.4f} -> cand23={j_c23:.4f}", flush=True)

        if b_auc >= best_cand_auc:
            best_cand_auc = b_auc
            best_ep = ep
            best_va_probs = vp.copy()
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    # Load best fold checkpoint and score Dev (143)
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dev_probs = score_domain_matrix(model, tokenizer, premises_dv, HARM_DOMAINS, device, ent_i, other_i)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": best_ep, "state_dict": best_state}, OUT_DIR / f"nli_fold{fold_idx}_best.pt")
    np.savez_compressed(OUT_DIR / f"fold{fold_idx}_oof_dev.npz", va_idx=va_idx, va_probs=best_va_probs, dev_probs=dev_probs, best_epoch=best_ep)
    if torch.cuda.is_available():
        print(f"=== FOLD {fold_idx} SAVED (best_ep={best_ep}) | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | Time={time.time()-t0:.1f}s ===", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train specified CV folds of FT-NLI safely")
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")

    premises_tr = [build_premise(ex, dp) for ex in train_ex]
    premises_dv = [build_premise(ex, dp) for ex in dev_ex]

    for k in args.folds:
        train_one_fold(k, train_ex, dev_ex, splits, Y_dom_tr, true_dom_tr, bundle, sig, premises_tr, premises_dv)


if __name__ == "__main__":
    main()
