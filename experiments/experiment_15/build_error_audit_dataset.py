"""Experiment 15 (Step 1): Build Strict Out-of-Fold Model-Prediction-vs-Gold Error Audit Dataset.

Uses ONLY strictly unseen per-fold Out-of-Fold probabilities from best_08403 (oof_4src)
combined with Experiment 11 (oof_nli), decoded per fold by ExpectedJaccardDecoder fitted
strictly on that fold's training split (zero target leakage).

Saves:
  - output/oof_error_audit_568.jsonl : full per-scenario Model Prediction vs Gold Label audit
  - output/error_audit_summary.json  : exact counts and token-length stats
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import joblib
import numpy as np

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_DIR = ROOT_DIR / "experiments" / "experiment_11"
EXP12_DIR = ROOT_DIR / "experiments" / "experiment_12"
EXP13_DIR = ROOT_DIR / "experiments" / "experiment_13"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP15_DIR / "output"

BNDRY_PATH = EXP13_DIR / "domain_boundary_contrast.jsonl"
V2_PATH = EXP12_DIR / "custom_contrastive_v2.jsonl"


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


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def apply_cand23(base: np.ndarray, nli: np.ndarray, nmh_idx: int, w: float = 0.20, shift: float = -1.2) -> np.ndarray:
    vn = sigm(logit(nli) + shift)
    out = base.copy()
    for r in range(len(base)):
        if base[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(base.shape[1]) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
    return out


def classify_error(gold: List[str], pred: List[str], nmh: str) -> str:
    sg, sp = set(gold), set(pred)
    if sg == sp:
        return "ExactMatch"
    if nmh in sp and nmh not in sg:
        return "FalseSafe"
    if nmh not in sp and nmh in sg:
        return "FalseRisky"
    if nmh not in sp and sp < sg:
        return "Missed2ndDomain"
    if nmh not in sg and nmh not in sp and sg < sp:
        return "OverPredictedExtra2nd"
    return "DomainSwap"


def main() -> None:
    dp = _load_isolated("exp03_dp_15b", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    ir = _load_isolated("exp11_ir_15b", EXP11_DIR / "input_refiner.py", EXP11_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_DIR / "output" / "nli_5fold_oof_dev.npz")

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)

    oof4 = sig["oof_4src"]
    oof_c23 = apply_cand23(oof4, e11["oof_nli"], nmh_idx, 0.20, -1.2)
    true_tr = [e.risk_domains for e in train_ex]

    # Decode strictly per fold (fit decoder on tr_idx, decode va_idx)
    pred_oof: List[List[str]] = [[] for _ in range(len(train_ex))]
    fold_of = np.zeros(len(train_ex), dtype=int)
    for f, (tr_idx, va_idx) in enumerate(splits):
        dec_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_c23[tr_idx], [true_tr[k] for k in tr_idx])
        va_preds = dec_f.predict(oof_c23[va_idx])
        for pos, idx in enumerate(va_idx):
            pred_oof[idx] = va_preds[pos]
            fold_of[idx] = f

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    err_counts = Counter()
    swaps = Counter()
    halluc_cnt = Counter()
    missed_cnt = Counter()
    word_lens = []

    audit_path = OUT_DIR / "oof_error_audit_568.jsonl"
    with open(audit_path, "w", encoding="utf-8", newline="\n") as f:
        for i, ex in enumerate(train_ex):
            gold = list(ex.risk_domains)
            pred = list(pred_oof[i])
            etype = classify_error(gold, pred, NMH)
            err_counts[etype] += 1
            hallucinated = sorted(set(pred) - set(gold))
            missed = sorted(set(gold) - set(pred))
            for d in hallucinated:
                halluc_cnt[d] += 1
            for d in missed:
                missed_cnt[d] += 1
            if etype == "DomainSwap":
                for dp_i in hallucinated:
                    for dg_i in missed:
                        swaps[f"{dp_i} -> {dg_i}"] += 1

            prem, _ = ir.refine_input_premise(ex, dp)
            word_lens.append(len(prem.split()))
            top3 = sorted(
                [(HARM[c], round(float(oof_c23[i, c]), 4)) for c in range(len(HARM))],
                key=lambda x: x[1],
                reverse=True,
            )[:4]
            rec = {
                "idx": i,
                "fold": int(fold_of[i]),
                "example_id": ex.example_id,
                "error_type": etype,
                "gold_domains": gold,
                "pred_domains": pred,
                "hallucinated_domains": hallucinated,
                "missed_domains": missed,
                "top_ensemble_probs": top3,
                "refined_word_count": len(prem.split()),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bndry_n = sum(1 for ln in open(BNDRY_PATH, encoding="utf-8") if ln.strip())
    v2_n = sum(1 for ln in open(V2_PATH, encoding="utf-8") if ln.strip())
    j2a_strict = float(
        np.mean([len(set(g) & set(p)) / len(set(g) | set(p)) for g, p in zip(true_tr, pred_oof)])
    )

    summary = {
        "total_train_oof": len(train_ex),
        "strict_oof_jaccard_baseline": round(j2a_strict, 4),
        "error_breakdown": dict(err_counts),
        "total_mistakes": int(len(train_ex) - err_counts["ExactMatch"]),
        "hallucinated_domain_counts": dict(halluc_cnt.most_common()),
        "missed_domain_counts": dict(missed_cnt.most_common()),
        "domain_swap_pairs": dict(swaps.most_common()),
        "synthetic_boundary_rows": bndry_n,
        "synthetic_v2_rows": v2_n,
        "refined_premise_words": {
            "mean": round(float(np.mean(word_lens)), 1),
            "p95": int(np.percentile(word_lens, 95)),
            "max": int(np.max(word_lens)),
        },
    }
    (OUT_DIR / "error_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
