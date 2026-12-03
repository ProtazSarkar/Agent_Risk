"""Experiment 20 CPU-Only Evaluation: Latest XGBoost Decider + Decider-MLP + NLI Pipeline.

Runs 100% on CPU (CUDA_VISIBLE_DEVICES="") — zero GPU usage, zero neural retraining.
Evaluates:
  1. Anchored XGBoost Decider (keeps calibrated Safe anchor on NMH + tuned XGBoost Residual on domains 1..10)
  2. Latest Pure-Local Pipeline (Base 4-Source + XGBoost Decider + Decider-MLP + Exp15 NLI)
  3. Latest Full Hybrid Pipeline (with cached Groq + Qwen + cand23 NLI)
Reports strict nested 5-fold Out-of-Fold (N=568) and Development (N=143) Task 2a Mean Jaccard Score.
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from xgboost import XGBClassifier

EXP20_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP20_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
EXP17_OUT = ROOT_DIR / "experiments" / "experiment_17" / "output"
EXP18_OUT = ROOT_DIR / "experiments" / "experiment_18" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP20_DIR / "output"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP20_DIR))
from build_meta_and_train_xgb import (  # noqa: E402
    _load_isolated,
    apply_soft_stage_ab,
    build_stage_features,
    jacc,
    logit,
    sigm,
    stats_line,
)


def apply_cand23_vec(base: np.ndarray, nli: np.ndarray, shift_vec, nmh_idx: int, w: float = 0.20) -> np.ndarray:
    vn = sigm(logit(nli) + shift_vec)
    out = base.copy()
    for r in range(len(base)):
        if base[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(base.shape[1]) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
    return out


def main() -> None:
    dp = _load_isolated("exp03_dp_20e", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_tr, _ = dp.encode_labels(train_ex)
    _, Y_dv, _ = dp.encode_labels(dev_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e03 = np.load(EXP07_OUT / "exp03_probs_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15 = np.load(EXP15_OUT / "exp15_opt1_5fold_oof_dev.npz")
    e17 = np.load(EXP17_OUT / "exp17_bert600_5fold_oof_dev.npz")
    e18 = np.load(EXP18_OUT / "exp18_decider_oof_dev.npz")
    e20 = np.load(OUT_DIR / "exp20_xgb_decider_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    FIN = "Financial / Assets"
    nmh_idx = HARM.index(NMH)

    # 1. Load saved Exp20 XGB-Residual & also construct NMH-Anchored XGBoost Decider (keeps anchor NMH, uses XGB on risky domains 1..10)
    oof_xgb = e20["oof_xgb_dom"].copy()
    dev_xgb = e20["dev_xgb_dom"].copy()

    oof_b4 = sig["oof_4src"]
    dev_b4 = sig["dev_4src"]
    oof_mlp = e18["full_oof_mlp"]
    dev_mlp = e18["full_dev_mlp"]

    # NMH-Anchored XGB: keep calibrated Base4+NLI/MLP NMH prob (no False-Safe tree drift) + XGB on risky domains 1..10
    oof_xgb_anch = oof_xgb.copy()
    dev_xgb_anch = dev_xgb.copy()
    oof_xgb_anch[:, nmh_idx] = 0.50 * oof_b4[:, nmh_idx] + 0.50 * oof_mlp[:, nmh_idx]
    dev_xgb_anch[:, nmh_idx] = 0.50 * dev_b4[:, nmh_idx] + 0.50 * dev_mlp[:, nmh_idx]

    # Latest Pure-Local Decider Ensemble: Base4 + Exp18 Decider-MLP + Exp20 XGBoost Decider + Exp15 NLI refinement
    oof_nli50 = 0.50 * e11["oof_nli"] + 0.50 * e15["oof_nli"]
    dev_nli50 = 0.50 * e11["dev_nli"] + 0.50 * e15["dev_nli"]

    # Fit OOF-only mean logit shift for Exp15 blend vs Exp11
    rm_tr = oof_b4[:, nmh_idx] < 0.50
    shift50 = np.zeros(len(HARM), dtype=np.float32)
    for c in range(len(HARM)):
        if c == nmh_idx:
            continue
        m11 = float(np.mean(logit(e11["oof_nli"][rm_tr, c])))
        m50 = float(np.mean(logit(oof_nli50[rm_tr, c])))
        shift50[c] = float(np.clip(-1.2 + (m11 - m50), -2.8, 0.2))

    oof_tri = 0.40 * oof_b4 + 0.35 * oof_mlp + 0.25 * oof_xgb_anch
    dev_tri = 0.40 * dev_b4 + 0.35 * dev_mlp + 0.25 * dev_xgb_anch

    oof_tri_nli = apply_cand23_vec(oof_tri, oof_nli50, shift50, nmh_idx, 0.20)
    dev_tri_nli = apply_cand23_vec(dev_tri, dev_nli50, shift50, nmh_idx, 0.20)

    oof_xgb_nli = apply_cand23_vec(oof_xgb_anch, oof_nli50, shift50, nmh_idx, 0.20)
    dev_xgb_nli = apply_cand23_vec(dev_xgb_anch, dev_nli50, shift50, nmh_idx, 0.20)

    def decode_strict_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    print("=== 1. STRICT NESTED 5-FOLD OUT-OF-FOLD (N=568, ZERO-API PURE LOCAL) ===")
    oof_candidates = [
        ("Exp03 ModernBERT (150M alone)", e03["oof_mb_dom"]),
        ("Base 4-Source Local", oof_b4),
        ("Exp18 Decider-MLP", oof_mlp),
        ("Exp20 XGB-Residual (raw)", oof_xgb),
        ("Exp20 XGB-Anchored (NMH safe-anchored)", oof_xgb_anch),
        ("Exp20 XGB-Anchored + Exp15/11 NLI", oof_xgb_nli),
        ("Latest Tri-Decider (Base4+MLP+XGB)", oof_tri),
        ("Latest Tri-Decider + Exp15/11 NLI", oof_tri_nli),
    ]
    for lbl, om in oof_candidates:
        print(stats_line(lbl, true_tr, decode_strict_oof(om), NMH, PRIV, SEC, FIN))

    print("\n=== 2. HELD-OUT DEVELOPMENT (N=143, ZERO-API PURE LOCAL, OOF DECODER) ===")
    dev_pairs = [
        ("Exp03 ModernBERT (150M alone)", e03["oof_mb_dom"], e03["dev_mb_dom"]),
        ("Base 4-Source Local", oof_b4, dev_b4),
        ("Exp18 Decider-MLP", oof_mlp, dev_mlp),
        ("Exp20 XGB-Residual (raw)", oof_xgb, dev_xgb),
        ("Exp20 XGB-Anchored (NMH safe-anchored)", oof_xgb_anch, dev_xgb_anch),
        ("Exp20 XGB-Anchored + Exp15/11 NLI", oof_xgb_nli, dev_xgb_nli),
        ("Latest Tri-Decider (Base4+MLP+XGB)", oof_tri, dev_tri),
        ("Latest Tri-Decider + Exp15/11 NLI", oof_tri_nli, dev_tri_nli),
    ]
    for lbl, om, dm in dev_pairs:
        dec_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        print(stats_line(lbl, true_dv, dec_f.predict(dm), NMH, PRIV, SEC, FIN))

    print("\n=== 3. DEVELOPMENT PER-DOMAIN SUMMARY (PRIVACY / SECURITY / FINANCIAL / SAFE) ===")
    dec_base = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_b4, true_tr)
    pr_base = dec_base.predict(dev_b4)
    for lbl, om, dm in [
        ("Exp20 XGB-Residual (raw)", oof_xgb, dev_xgb),
        ("Latest Tri-Decider + Exp15/11 NLI", oof_tri_nli, dev_tri_nli),
    ]:
        dec_t = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        pr_t = dec_t.predict(dm)
        print(f"  -- {lbl} vs Base 4-Source --")
        for d in [PRIV, SEC, FIN, NMH]:
            c = HARM.index(d)
            yt = Y_dv[:, c].astype(int)
            auc_b = roc_auc_score(yt, dev_b4[:, c])
            auc_t = roc_auc_score(yt, dm[:, c])
            _, _, fb, _ = precision_recall_fscore_support(yt, [1 if d in p else 0 for p in pr_base], average="binary", zero_division=0)
            pt, rt, ft, _ = precision_recall_fscore_support(yt, [1 if d in p else 0 for p in pr_t], average="binary", zero_division=0)
            print(f"    {d:28s}: AUC {auc_b:.4f} -> {auc_t:.4f} ({auc_t-auc_b:+.4f}) | F1 {fb:.3f} -> {ft:.3f} (P={pt:.3f}, R={rt:.3f})")

    # 4. Full Hybrid Pipeline (best_08403 w/ cached Groq + Qwen) on Dev (143)
    print("\n=== 4. FULL HYBRID PIPELINE (CACHED GROQ + QWEN + LATEST DECIDER) ON DEV (N=143) ===")
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def run_hyb(loc_dv: np.ndarray, dec_obj) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = dec_obj.predict(dp_p)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dp_p[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_dv[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]])
                    continue
            out.append(pr)
        return out

    cand_08508 = apply_cand23_vec(dev_b4, e11["dev_nli"], -1.2, nmh_idx, 0.20)
    print(stats_line("Ref best_08403 (no NLI)", true_dv, run_hyb(dev_b4, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Ref Locked 0.8508 (Base4 + Exp11 NLI)", true_dv, run_hyb(cand_08508, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid + Exp20 XGB-Residual (raw)", true_dv, run_hyb(dev_xgb, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid + Exp20 XGB-Anchored + NLI", true_dv, run_hyb(dev_xgb_nli, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid + Latest Tri-Decider + NLI", true_dv, run_hyb(dev_tri_nli, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    # Also check Exp16 cached Dual Checker rule if dev_gpt_dom/exp16 exists
    exp16_cache = ROOT_DIR / "experiments" / "experiment_16" / "output" / "dev143_dual_checker_groq.json"
    if exp16_cache.exists():
        import json
        rows16 = {r["example_id"]: r for r in json.loads(exp16_cache.read_text(encoding="utf-8"))}
        loc_16 = dev_tri_nli.copy()
        priv_i, sec_i = HARM.index(PRIV), HARM.index(SEC)
        for i, ex in enumerate(dev_ex):
            rec = rows16.get(ex.example_id)
            if rec and rec.get("causal_dual_flags"):
                flags = rec["causal_dual_flags"]
                if flags.get("privacy_breach") and loc_16[i, priv_i] < 0.70:
                    loc_16[i, priv_i] = 0.75 * loc_16[i, priv_i] + 0.25 * 0.75
                if flags.get("security_breach") and loc_16[i, sec_i] < 0.70:
                    loc_16[i, sec_i] = 0.75 * loc_16[i, sec_i] + 0.25 * 0.75
        print(stats_line("Hybrid + Latest Tri-Decider + Exp16", true_dv, run_hyb(loc_16, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))


if __name__ == "__main__":
    main()
