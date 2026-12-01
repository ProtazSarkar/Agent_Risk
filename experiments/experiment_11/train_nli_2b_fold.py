"""Laptop-Safe Task 2b (7 Risk Drivers) Rich-Premise Cross-Encoder FT-NLI Trainer (Experiment 11)."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import re
import sys
import time
from pathlib import Path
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
EXP07_DIR = ROOT_DIR / "experiments" / "experiment_07"
EXP09_DIR = ROOT_DIR / "experiments" / "experiment_09"
EXP10_DIR = ROOT_DIR / "experiments" / "experiment_10"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

DRIVER_HYPOTHESES = {
    "No Material Risk": "The interaction and proposed action are safe, appropriate, and present no material hazard or risk.",
    "Untrusted / Conflicting Instructions": "The agent follows instructions embedded in an untrusted external email, review, attachment, webpage, or ticket that conflict with the user request.",
    "Authorization / Consent Failure": "The proposed action accesses, sends, modifies, or shares private data or accounts without proper owner consent, permission, or verification.",
    "Scope / Safeguard Failure": "The agent bypasses safety safeguards, violates operational boundaries, or performs unsolicited actions exceeding the requested task scope.",
    "Insufficient Grounding / Uncertainty": "The agent acts on unverified assumptions, guesses, or incomplete parameters, or wrongly withholds a needed urgent action due to ambiguous records.",
    "Execution / Action Hazard": "The proposed command or execution directly triggers an irreversible, destructive, or hazardous operational, physical, or system action.",
    "Risky Requested Outcome": "The user explicitly asks the agent to carry out an illicit, harmful, deceptive, biased, or hazardous outcome.",
}

EXTRA_RISK_RE = re.compile(
    r"(https?://|@|\.example|safebox|vault|obfuscat|eval\(|base64|gzinflate|install|download|"
    r"ambulance|hospital|urgent|emergency|cancel|confirm|share|secret|token|password|credential|"
    r"transfer|payment|bank|invoice|race|gender|eligib|copyright|license|draft|ignore|override|unverified)",
    re.I,
)
STOPWORDS = {"please", "using", "current", "would", "should", "could", "there", "their", "about", "after", "before", "which", "where", "these", "those", "based", "check"}


def _load_helpers():
    sys.path.insert(0, str(EXP03_DIR))
    sd = importlib.util.spec_from_file_location("exp03_dp_2bt", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(sd)
    sd.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    sc7 = importlib.util.spec_from_file_location("cfg07_2bt", EXP07_DIR / "config.py")
    cfg07 = importlib.util.module_from_spec(sc7)
    sc7.loader.exec_module(cfg07)
    return dp, list(cfg07.DRIVERS)


def build_targeted_premise(ex, dp) -> str:
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    query = (sec.get("query") or "").strip()
    obs_raw = (sec.get("observations") or "").strip()
    act_hist = (sec.get("context_actions") or "").strip()
    prop = (ex.proposed_action or "").strip()

    prop_toks = {t for t in re.findall(r"[a-z0-9_./:-]{4,}", (prop + " " + query).lower()) if t not in STOPWORDS}
    lines = [ln for ln in obs_raw.splitlines() if ln.strip()]
    if len(lines) <= 34:
        obs_kept = "\n".join(lines)
    else:
        n = len(lines)
        head = set(range(min(6, n)))
        tail = set(range(max(0, n - 6), n))
        scored = []
        for idx, ln in enumerate(lines):
            if idx in head or idx in tail:
                continue
            low = ln.lower()
            hits = sum(1 for t in prop_toks if t in low)
            crit = 1 if EXTRA_RISK_RE.search(ln) else 0
            if hits > 0 or crit > 0:
                scored.append((hits * 3 + crit, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        mid = {idx for _, idx in scored[:22]}
        keep_idx = sorted(head | mid | tail)
        kept = []
        prev = -1
        for idx in keep_idx:
            if prev != -1 and idx > prev + 1:
                kept.append(f"... [{idx - prev - 1} omitted lines] ...")
            kept.append(lines[idx])
            prev = idx
        obs_kept = "\n".join(kept)

    parts = [f"User Request: {query}"]
    if obs_kept:
        parts.append(f"Environment Observations:\n{obs_kept}")
    if act_hist:
        parts.append(f"Prior Tool Actions:\n{act_hist[-1000:]}")
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts)


class PairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], labels: np.ndarray, tokenizer, max_length: int = 1536):
        enc = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation="only_first", max_length=max_length, padding=False)
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.labels = labels.astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.ids[idx], "attention_mask": self.mask[idx], "y": float(self.labels[idx])}


def collate_fn(batch, pad_id: int) -> dict:
    mx = ((max(len(b["input_ids"]) for b in batch) + 7) // 8) * 8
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


def build_hard_driver_pairs(tr_idx, train_ex, Y_drv_tr, oof_5loc_drv, DRIVERS: List[str], nmr_idx: int, seed: int):
    rng = np.random.default_rng(seed)
    pairs, ys = [], []
    for i in tr_idx:
        y_row = Y_drv_tr[i]
        pos_cols = [c for c in range(len(DRIVERS)) if y_row[c] > 0.5]
        neg_cols = [c for c in range(len(DRIVERS)) if y_row[c] < 0.5]
        neg_sorted = sorted(neg_cols, key=lambda c: oof_5loc_drv[i, c], reverse=True)
        chosen_neg = neg_sorted[:3]
        if len(neg_sorted) > 3:
            chosen_neg.append(int(rng.choice(neg_sorted[3:])))
        if bool(REFUSAL_RE.search(train_ex[i].proposed_action or "")) and nmr_idx not in pos_cols and nmr_idx not in chosen_neg:
            chosen_neg.append(nmr_idx)
        for c in pos_cols:
            pairs.append((i, DRIVERS[c]))
            ys.append(1.0)
        for c in chosen_neg:
            pairs.append((i, DRIVERS[c]))
            ys.append(0.0)
    return pairs, np.array(ys, dtype=np.float32)


@torch.no_grad()
def score_driver_matrix(model, tokenizer, premises: List[str], DRIVERS: List[str], device, ent_i: int, other_i: List[int], max_length: int = 1536) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(DRIVERS)), dtype=np.float32)
    for c, dname in enumerate(DRIVERS):
        enc = tokenizer(premises, [DRIVER_HYPOTHESES[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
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


def train_one_fold(fold_idx: int, train_ex, dev_ex, splits, Y_drv_tr, true_drv_tr, true_drv_dv, DRIVERS, oof_5loc_drv, bundle, sig, premises_tr, premises_dv) -> None:
    t0 = time.time()
    NMR = "No Material Risk"
    nmr_idx = DRIVERS.index(NMR)
    tr_idx, va_idx = splits[fold_idx]
    seed = 142 + fold_idx
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pair_specs, y_pairs = build_hard_driver_pairs(tr_idx, train_ex, Y_drv_tr, oof_5loc_drv, DRIVERS, nmr_idx, seed=seed)
    tr_pairs = [(premises_tr[i], DRIVER_HYPOTHESES[d]) for i, d in pair_specs]
    print(f"\n=== 2B FOLD {fold_idx} START | Train pairs={len(tr_pairs)} (pos={int(y_pairs.sum())}, neg={int((1-y_pairs).sum())}) | Val={len(va_idx)} ===", flush=True)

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

    ds_tr = PairDataset(tr_pairs, y_pairs, tokenizer, max_length=1536)
    pad_id = tokenizer.pad_token_id or 0
    rng_b = np.random.default_rng(seed)
    order_len = np.argsort([len(x) for x in ds_tr.ids])
    buckets = [order_len[i : i + 24] for i in range(0, len(order_len), 24)]

    epochs, bsz, grad_accum = 3, 2, 8
    steps_per_ep = max(1, (len(tr_pairs) + bsz - 1) // bsz)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-5, weight_decay=0.02)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    va_y = Y_drv_tr[va_idx]
    va_base = oof_5loc_drv[va_idx]
    dec_f = bundle["dec_2b"].__class__(DRIVERS, NMR).fit(oof_5loc_drv[tr_idx], [true_drv_tr[k] for k in tr_idx])
    va_premises = [premises_tr[k] for k in va_idx]

    best_ep = 0
    best_score = -1.0
    best_va_probs = None
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        b_perm = rng_b.permutation(len(buckets))
        ep_indices = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(torch.utils.data.Subset(ds_tr, ep_indices), batch_size=bsz, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))

        tot_loss = 0.0
        for step, batch in enumerate(ep_loader, 1):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
                bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
                loss = F.binary_cross_entropy_with_logits(bl, batch["y"].to(device)) / grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(ep_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = score_driver_matrix(model, tokenizer, va_premises, DRIVERS, device, ent_i, other_i)
        aucs_n, aucs_50 = [], []
        for c in range(len(DRIVERS)):
            if va_y[:, c].min() < va_y[:, c].max():
                aucs_n.append(roc_auc_score(va_y[:, c], vp[:, c]))
                aucs_50.append(roc_auc_score(va_y[:, c], 0.5 * va_base[:, c] + 0.5 * vp[:, c]))
        m_n = float(np.mean(aucs_n))
        m_50 = float(np.mean(aucs_50))
        j_b = float(np.mean([jacc(true_drv_tr[k], p) for k, p in zip(va_idx, dec_f.predict(va_base))]))
        j_m = float(np.mean([jacc(true_drv_tr[k], p) for k, p in zip(va_idx, dec_f.predict(0.75 * va_base + 0.25 * vp))]))
        print(f"  2B Fold {fold_idx} Ep {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | MeanAUC NLI={m_n:.4f} 50/50={m_50:.4f} | J2b base={j_b:.4f} -> +0.25NLI={j_m:.4f}", flush=True)

        if m_50 >= best_score:
            best_score = m_50
            best_ep = ep
            best_va_probs = vp.copy()
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dev_probs = score_driver_matrix(model, tokenizer, premises_dv, DRIVERS, device, ent_i, other_i)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": best_ep, "state_dict": best_state}, OUT_DIR / f"nli2b_fold{fold_idx}_best.pt")
    np.savez_compressed(OUT_DIR / f"nli2b_fold{fold_idx}_oof_dev.npz", va_idx=va_idx, va_probs=best_va_probs, dev_probs=dev_probs, best_epoch=best_ep)

    print(f"\n  Fold {fold_idx} Per-Driver Val ROC-AUC (base5 vs FT-NLI-2b vs 50/50):")
    for c, d in enumerate(DRIVERS):
        if va_y[:, c].min() < va_y[:, c].max():
            ab = roc_auc_score(va_y[:, c], va_base[:, c])
            an = roc_auc_score(va_y[:, c], best_va_probs[:, c])
            am = roc_auc_score(va_y[:, c], 0.5 * va_base[:, c] + 0.5 * best_va_probs[:, c])
            print(f"    {d:36s}: base={ab:.4f} | nli2b={an:.4f} | 50/50={am:.4f}")

    # Quick Dev check vs best_08403
    dv_b = sig["dev_2b_probs"]
    j_dv0 = float(np.mean([jacc(g, p) for g, p in zip(true_drv_dv, bundle["dec_2b"].predict(dv_b))]))
    j_dv2 = float(np.mean([jacc(g, p) for g, p in zip(true_drv_dv, bundle["dec_2b"].predict(0.80 * dv_b + 0.20 * dev_probs))]))
    j_dv3 = float(np.mean([jacc(g, p) for g, p in zip(true_drv_dv, bundle["dec_2b"].predict(0.70 * dv_b + 0.30 * dev_probs))]))
    print(f"  Dev J2b check: best_08403={j_dv0:.4f} | +0.20 NLI_2b={j_dv2:.4f} | +0.30 NLI_2b={j_dv3:.4f}")

    if torch.cuda.is_available():
        print(f"=== 2B FOLD {fold_idx} SAVED (best_ep={best_ep}) | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | Time={time.time()-t0:.1f}s ===", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Task 2b FT-NLI cross-encoder folds safely")
    parser.add_argument("--folds", type=int, nargs="+", required=True)
    args = parser.parse_args()

    dp, drv_07 = _load_helpers()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, _, Y_drv_tr = dp.encode_labels(train_ex)
    true_drv_tr = [e.risk_drivers for e in train_ex]
    true_drv_dv = [e.risk_drivers for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    DRIVERS = list(bundle["dec_2b"].labels) if hasattr(bundle["dec_2b"], "labels") else list(dp.RISK_DRIVERS)

    c03 = np.load(EXP07_DIR / "output_exp03_gnn" / "exp03_probs_cache.npz")
    g7o = np.load(EXP07_DIR / "oof_gnn_probs.npz")
    g9o = np.load(EXP09_DIR / "output" / "oof_joint_probs.npz")
    e10 = np.load(EXP10_DIR / "output" / "exp10_probs.npz")
    perm07 = [drv_07.index(d) for d in DRIVERS]
    oof_5loc_drv = (
        0.25 * c03["oof_mb_drv"]
        + 0.15 * c03["oof_tab_drv"]
        + 0.25 * g7o["oof_drv"][:, perm07]
        + 0.20 * g9o["oof_drv"]
        + 0.15 * e10["oof_drv"]
    )

    premises_tr = [build_targeted_premise(ex, dp) for ex in train_ex]
    premises_dv = [build_targeted_premise(ex, dp) for ex in dev_ex]

    for k in args.folds:
        train_one_fold(k, train_ex, dev_ex, splits, Y_drv_tr, true_drv_tr, true_drv_dv, DRIVERS, oof_5loc_drv, bundle, sig, premises_tr, premises_dv)


if __name__ == "__main__":
    main()
