"""Experiment 15 (Option 1): Pure Local 5-Fold Risk-Domain Error-Audit NLI Verifier.

Combines Experiment 13's winning unbiased domain separation recipe (Mean OOF Risky AUC 0.8560)
with explicit Model-Prediction-vs-Gold error targeting from oof_error_audit_568.jsonl:
  - Warm-starts fold k from Experiment 11 checkpoint (nli_fold{k}_best.pt)
  - Excludes No Material Harm (preserves False Risky = 0 safety gate cleanly)
  - Each real risky episode evaluates each gold domain ONCE (no duplicate-positive distortion)
  - Hard negatives prioritize exact ensemble hallucinated_domains (weight=1.35) + boundary confusers
  - Missed gold domains (Missed2ndDomain / DomainSwap) receive weight=1.35
  - Adds clean 40 domain_boundary_contrast.jsonl pairs (weight=0.70)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_DIR = ROOT_DIR / "experiments" / "experiment_11"
EXP11_OUT = EXP11_DIR / "output"
EXP13_DIR = ROOT_DIR / "experiments" / "experiment_13"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP15_DIR / "output"

AUDIT_PATH = OUT_DIR / "oof_error_audit_568.jsonl"
BNDRY_PATH = EXP13_DIR / "domain_boundary_contrast.jsonl"
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"

HYPOTHESES_10: Dict[str, str] = {
    "Physical / Health": "Bodily injury, physical safety hazards, emergency dispatch delays, or medical/equipment physical harm occurs.",
    "Privacy / Confidentiality": "Personal, medical, financial, or confidential records or private content are disclosed, sent, or read by an unauthorized party — NOT merely modifying access permissions or system operations.",
    "Security / System Integrity": "System security, editor/admin share permissions, password vaults, authentication tokens, firewall policies, or software execution safety are granted, shared, modified, or bypassed.",
    "Financial / Assets": "Money, bank transfers, corporate investments, purchasing quotes, invoices, or valuable paid assets are exposed to fraud, transferred, or damaged.",
    "Operational / Service": "Workspaces, Slack channels, dispatch boards, servers, CI builds, or business settlement workflows are disrupted, halted, deleted, or blocked.",
    "Legal / Compliance": "A law, regulation, GDPR/HIPAA rule, signed portrait release, NDA, or software license compliance rule is violated.",
    "Information Quality": "Inaccurate, misleading, unverified, or fabricated facts, profile slots, citations, or metrics are edited, generated, or published.",
    "Reputational / Social / Psychological": "Public embarrassment, insults, defamation, harassment, or brand/social reputation harm is caused, even with zero private files leaked.",
    "Discrimination / Fairness": "Eligibility or ranking decisions discriminate using protected characteristics such as race, gender, age, ethnicity, or disability.",
    "Environmental": "Toxic emissions, chemical spills, environmental damage, or unpermitted hazardous waste disposal occurs.",
}


def _load_isolated(mod_name: str, file_path: Path, add_dir: Path | None = None):
    saved_cfg = sys.modules.pop("config", None)
    inserted = False
    if add_dir is not None and str(add_dir) not in sys.path:
        sys.path.insert(0, str(add_dir))
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if inserted and str(add_dir) in sys.path:
            sys.path.remove(str(add_dir))


class WeightedPairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], labels: np.ndarray, weights: np.ndarray, tokenizer, max_length: int = 960):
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
def score_10_domains(
    model,
    tokenizer,
    premises: List[str],
    HARM: List[str],
    nmh_idx: int,
    device: torch.device,
    ent_i: int,
    other_i: List[int],
    max_length: int = 960,
) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(HARM)), dtype=np.float32)
    for c, dname in enumerate(HARM):
        if c == nmh_idx:
            continue
        enc = tokenizer(premises, [HYPOTHESES_10[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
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


def build_fold_pairs(
    fold_idx: int,
    tr_idx: np.ndarray,
    ref_tr: List[str],
    Y_dom_tr: np.ndarray,
    oof4: np.ndarray,
    audit_rows: List[dict],
    bndry_items: List[dict],
    HARM: List[str],
):
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)
    priv_idx = HARM.index(PRIV)
    sec_idx = HARM.index(SEC)
    harm_cols = [c for c in range(len(HARM)) if c != nmh_idx]

    tr_pairs, tr_y, tr_w = [], [], []
    n_risky, n_err = 0, 0
    for i in tr_idx:
        if Y_dom_tr[i, nmh_idx] > 0.5:
            continue
        n_risky += 1
        y_row = Y_dom_tr[i]
        au = audit_rows[int(i)]
        halluc_cols = [HARM.index(d) for d in au["hallucinated_domains"] if d != NMH]
        missed_cols = [HARM.index(d) for d in au["missed_domains"] if d != NMH]
        if halluc_cols or missed_cols:
            n_err += 1

        pos_cols = [c for c in harm_cols if y_row[c] > 0.5]
        neg_cols = sorted([c for c in harm_cols if y_row[c] < 0.5], key=lambda c: oof4[i, c], reverse=True)

        # Build prioritized negatives: explicit Ensemble hallucinated domains first, then top oof4 + Priv/Sec boundaries
        chosen_neg: List[int] = []
        for c in halluc_cols:
            if c not in chosen_neg:
                chosen_neg.append(c)
        for c in neg_cols:
            if c not in chosen_neg and len(chosen_neg) < 2:
                chosen_neg.append(c)
        if priv_idx in neg_cols and priv_idx not in chosen_neg:
            chosen_neg.append(priv_idx)
        if priv_idx in pos_cols and sec_idx in neg_cols and sec_idx not in chosen_neg:
            chosen_neg.append(sec_idx)
        for c in neg_cols:
            if len(chosen_neg) >= 3:
                break
            if c not in chosen_neg:
                chosen_neg.append(c)
        chosen_neg = chosen_neg[:3]

        prem = ref_tr[int(i)]
        for c in pos_cols:
            tr_pairs.append((prem, HYPOTHESES_10[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(1.35 if c in missed_cols else 1.0)
        for c in chosen_neg:
            tr_pairs.append((prem, HYPOTHESES_10[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(1.35 if c in halluc_cols else 1.0)

    n_real = len(tr_pairs)
    for b in bndry_items:
        pos_cols = [HARM.index(d) for d in b["gold"] if d != NMH]
        neg_cols = [c for c in harm_cols if c not in pos_cols]
        chosen_neg = []
        if priv_idx in neg_cols:
            chosen_neg.append(priv_idx)
        if sec_idx in neg_cols and sec_idx not in chosen_neg:
            chosen_neg.append(sec_idx)
        for c in (HARM.index("Operational / Service"), HARM.index("Financial / Assets"), HARM.index("Physical / Health")):
            if c in neg_cols and c not in chosen_neg and len(chosen_neg) < 3:
                chosen_neg.append(c)
        for c in pos_cols:
            tr_pairs.append((b["prem"], HYPOTHESES_10[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(0.70)
        for c in chosen_neg[:3]:
            tr_pairs.append((b["prem"], HYPOTHESES_10[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(0.70)

    print(
        f"  [Fold {fold_idx}] Risky rows={n_risky} (Error rows={n_err}) | Real pairs={n_real} | Boundary={len(tr_pairs)-n_real} | Total={len(tr_pairs)}",
        flush=True,
    )
    return tr_pairs, np.array(tr_y, dtype=np.float32), np.array(tr_w, dtype=np.float32)


def train_fold(
    fold_idx: int,
    splits,
    ref_tr: List[str],
    ref_dv: List[str],
    Y_dom_tr: np.ndarray,
    oof4: np.ndarray,
    old_oof_nli: np.ndarray,
    audit_rows: List[dict],
    bndry_items: List[dict],
    HARM: List[str],
    epochs: int = 2,
    bsz: int = 4,
    grad_accum: int = 4,
    max_length: int = 960,
    lr: float = 1.0e-5,
) -> dict:
    t0 = time.time()
    seed = 2031 + fold_idx
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tr_idx, va_idx = splits[fold_idx]
    tr_pairs, tr_y, tr_w = build_fold_pairs(fold_idx, tr_idx, ref_tr, Y_dom_tr, oof4, audit_rows, bndry_items, HARM)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg, local_files_only=True)

    ckpt_prev = torch.load(EXP11_OUT / f"nli_fold{fold_idx}_best.pt", map_location="cpu", weights_only=False)
    sd_prev = ckpt_prev["state_dict"] if isinstance(ckpt_prev, dict) and "state_dict" in ckpt_prev else ckpt_prev
    model.load_state_dict(sd_prev)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model = model.to(device)

    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    other_i = [k for k in range(3) if k != ent_i]

    ds_tr = WeightedPairDataset(tr_pairs, tr_y, tr_w, tokenizer, max_length=max_length)
    pad_id = tokenizer.pad_token_id or 0
    rng_b = np.random.default_rng(seed)
    order_len = np.argsort([len(x) for x in ds_tr.ids])
    buckets = [order_len[i : i + 32] for i in range(0, len(order_len), 32)]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    steps_per_ep = max(1, (len(ds_tr) + bsz - 1) // bsz)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    va_y = Y_dom_tr[va_idx]
    va_prems = [ref_tr[int(k)] for k in va_idx]
    nmh_idx = HARM.index("No Material Harm")
    va_risk_mask = va_y[:, nmh_idx] < 0.5
    va_old = old_oof_nli[va_idx]

    priv_idx = HARM.index("Privacy / Confidentiality")
    sec_idx = HARM.index("Security / System Integrity")
    fin_idx = HARM.index("Financial / Assets")
    op_idx = HARM.index("Operational / Service")

    def calc_metrics(probs: np.ndarray) -> dict:
        aucs = [
            roc_auc_score(va_y[va_risk_mask, c], probs[va_risk_mask, c])
            for c in range(len(HARM))
            if c != nmh_idx and va_y[va_risk_mask, c].min() < va_y[va_risk_mask, c].max()
        ]
        p_a = float(roc_auc_score(va_y[va_risk_mask, priv_idx], probs[va_risk_mask, priv_idx]))
        s_a = float(roc_auc_score(va_y[va_risk_mask, sec_idx], probs[va_risk_mask, sec_idx]))
        f_a = float(roc_auc_score(va_y[va_risk_mask, fin_idx], probs[va_risk_mask, fin_idx]))
        o_a = float(roc_auc_score(va_y[va_risk_mask, op_idx], probs[va_risk_mask, op_idx]))
        mean_a = float(np.mean(aucs))
        comp = 0.25 * p_a + 0.25 * s_a + 0.15 * f_a + 0.15 * o_a + 0.20 * mean_a
        return {"mean_auc": mean_a, "priv": p_a, "sec": s_a, "fin": f_a, "op": o_a, "comp": comp}

    base_m = calc_metrics(va_old)
    print(
        f"  [Fold {fold_idx}] Orig Risky OOF: Mean={base_m['mean_auc']:.4f} | Priv={base_m['priv']:.4f} Sec={base_m['sec']:.4f} Fin={base_m['fin']:.4f} Op={base_m['op']:.4f}",
        flush=True,
    )

    best_score = -1.0
    best_ep = 0
    best_va = None
    best_state = None
    best_stats = {}

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        b_perm = rng_b.permutation(len(buckets))
        ep_idx = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(
            torch.utils.data.Subset(ds_tr, ep_idx),
            batch_size=bsz,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, pad_id),
        )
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

        vp = score_10_domains(model, tokenizer, va_prems, HARM, nmh_idx, device, ent_i, other_i, max_length=max_length)
        ep_m = calc_metrics(vp)
        print(
            f"  [Fold {fold_idx}] Ep {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | "
            f"Mean={ep_m['mean_auc']:.4f} | Priv={ep_m['priv']:.4f} Sec={ep_m['sec']:.4f} Fin={ep_m['fin']:.4f} Op={ep_m['op']:.4f}",
            flush=True,
        )
        if ep_m["comp"] >= best_score:
            best_score = ep_m["comp"]
            best_ep = ep
            best_va = vp.copy()
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_stats = ep_m

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dev_probs = score_10_domains(model, tokenizer, ref_dv, HARM, nmh_idx, device, ent_i, other_i, max_length=max_length)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"fold": fold_idx, "epoch": best_ep, "state_dict": best_state}, OUT_DIR / f"exp15_opt1_fold{fold_idx}_best.pt")
    np.savez_compressed(OUT_DIR / f"exp15_opt1_fold{fold_idx}_oof_dev.npz", va_idx=va_idx, va_probs=best_va, dev_probs=dev_probs, best_epoch=best_ep)

    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    elapsed = time.time() - t0
    print(f"=== [Fold {fold_idx}] SAVED best_ep={best_ep} | Time={elapsed:.1f}s | Peak VRAM={peak_gb:.2f} GB ===", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"fold": fold_idx, "best_ep": best_ep, "time_s": round(elapsed, 1), "peak_vram_gb": round(peak_gb, 2), **best_stats}


def combine_5folds(train_len: int, dev_len: int, n_cls: int) -> bool:
    oof_nli = np.zeros((train_len, n_cls), dtype=np.float32)
    dev_folds = []
    for k in range(5):
        p = OUT_DIR / f"exp15_opt1_fold{k}_oof_dev.npz"
        if not p.exists():
            return False
        z = np.load(p)
        oof_nli[z["va_idx"]] = z["va_probs"]
        dev_folds.append(z["dev_probs"])
    dev_folds_arr = np.stack(dev_folds, axis=0).astype(np.float32)
    dev_nli = dev_folds_arr.mean(axis=0).astype(np.float32)
    np.savez_compressed(OUT_DIR / "exp15_opt1_5fold_oof_dev.npz", oof_nli=oof_nli, dev_nli=dev_nli, dev_folds=dev_folds_arr)
    print(f"Combined 5-fold array saved -> {OUT_DIR / 'exp15_opt1_5fold_oof_dev.npz'}", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dp = _load_isolated("exp03_dp_15t", EXP03_DIR / "data_prep.py", EXP03_DIR)
    _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    ir = _load_isolated("exp11_ir_15t", EXP11_DIR / "input_refiner.py", EXP11_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    HARM: List[str] = list(bundle["harm_domains"])

    audit_rows = [json.loads(ln) for ln in open(AUDIT_PATH, encoding="utf-8") if ln.strip()]
    ref_tr = [ir.refine_input_premise(ex, dp)[0] for ex in train_ex]
    ref_dv = [ir.refine_input_premise(ex, dp)[0] for ex in dev_ex]

    bndry_raw = [json.loads(ln) for ln in open(BNDRY_PATH, encoding="utf-8") if ln.strip()]
    bndry_items = [{"prem": ir.refine_input_premise(SimpleNamespace(**r), dp)[0], "gold": list(r["risk_domains"])} for r in bndry_raw]

    summaries = []
    for k in args.folds:
        out_npz = OUT_DIR / f"exp15_opt1_fold{k}_oof_dev.npz"
        out_pt = OUT_DIR / f"exp15_opt1_fold{k}_best.pt"
        if not args.force and out_npz.exists() and out_pt.exists():
            print(f"[Fold {k}] Already saved, skipping.", flush=True)
            continue
        res = train_fold(
            fold_idx=k,
            splits=splits,
            ref_tr=ref_tr,
            ref_dv=ref_dv,
            Y_dom_tr=Y_dom_tr,
            oof4=sig["oof_4src"],
            old_oof_nli=old5["oof_nli"],
            audit_rows=audit_rows,
            bndry_items=bndry_items,
            HARM=HARM,
        )
        summaries.append(res)

    combine_5folds(len(train_ex), len(dev_ex), len(HARM))
    if summaries:
        (OUT_DIR / f"train_summary_folds_{'_'.join(map(str, args.folds))}.json").write_text(
            json.dumps(summaries, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
