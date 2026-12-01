"""Comprehensive evaluation of the currently trained 3-Fold Experiment 15 NLI (Folds 0, 1, 2)."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP15_DIR / "output"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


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
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def apply_cand23(base: np.ndarray, nli: np.ndarray, shift_vec, nmh_idx: int, w: float = 0.20) -> np.ndarray:
    vn = sigm(logit(nli) + shift_vec)
    out = base.copy()
    for r in range(len(base)):
        if base[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(base.shape[1]) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
    return out


def row_str(label: str, true_sets: List[List[str]], pred_sets: List[List[str]], nmh: str, priv: str, sec: str) -> str:
    n = len(true_sets)
    j = float(np.mean([jacc(g, p) for g, p in zip(true_sets, pred_sets)]))
    ex = sum(set(g) == set(p) for g, p in zip(true_sets, pred_sets))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_sets, pred_sets))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_sets, pred_sets))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_sets, pred_sets))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_sets, pred_sets))
    sw = n - ex - fs - fr - m2 - o2
    fp = sum((priv in p) and (priv not in g) for g, p in zip(true_sets, pred_sets))
    ms = sum((sec in g) and (sec not in p) for g, p in zip(true_sets, pred_sets))
    return f"  {label:46s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FalsePriv={fp:2d} MissSec={ms:2d}"


def main() -> None:
    dp = _load_isolated("exp03_dp_3f", EXP03_DIR / "data_prep.py", EXP03_DIR)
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
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)

    fold_data = [np.load(OUT_DIR / f"exp15_opt1_fold{k}_oof_dev.npz") for k in (0, 1, 2)]
    va_idxs = [z["va_idx"] for z in fold_data]
    va_all = np.concatenate(va_idxs)
    oof15_3f = np.concatenate([z["va_probs"] for z in fold_data], axis=0)
    oof11_3f = e11["oof_nli"][va_all]

    dv_15_3f = np.mean([z["dev_probs"] for z in fold_data], axis=0).astype(np.float32)
    dv_11_3f = np.mean([e11["dev_folds"][k] for k in (0, 1, 2)], axis=0).astype(np.float32)
    dv_11_5f = e11["dev_nli"]
    # Hybrid 5-fold: Exp15 on Folds 0,1,2 + Exp11 on pending Folds 3,4
    dv_hyb_5f = np.mean(
        [fold_data[0]["dev_probs"], fold_data[1]["dev_probs"], fold_data[2]["dev_probs"], e11["dev_folds"][3], e11["dev_folds"][4]],
        axis=0,
    ).astype(np.float32)

    oof4 = sig["oof_4src"]
    dv4 = sig["dev_4src"]

    # 1. Per-domain Risky ROC-AUC on OOF Folds 0..2 and Dev
    rm_oof = Y_tr[va_all, nmh_idx] < 0.5
    rm_dv = Y_dv[:, nmh_idx] < 0.5
    print(f"=== 1. RISKY-ONLY PER-DOMAIN ROC-AUC ON FOLDS 0,1,2 OOF ({int(rm_oof.sum())} risky / {len(va_all)} total) ===")
    m11, m15 = [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_tr[va_all][rm_oof, c]
        if yc.min() < yc.max():
            a11 = roc_auc_score(yc, oof11_3f[rm_oof, c])
            a15 = roc_auc_score(yc, oof15_3f[rm_oof, c])
            m11.append(a11); m15.append(a15)
            print(f"  {d:36s} (sup={int(yc.sum()):3d}): Exp11_3F={a11:.4f} | Exp15_3F={a15:.4f} ({a15-a11:+.4f})")
    print(f"  --> MEAN 3-FOLD OOF RISKY AUC: Exp11_3F={np.mean(m11):.4f} | Exp15_3F={np.mean(m15):.4f}")

    print(f"\n=== 2. RISKY-ONLY PER-DOMAIN ROC-AUC ON DEVELOPMENT ({int(rm_dv.sum())} risky / 143) ===")
    dm11_3, dm11_5, dm15_3 = [], [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_dv[rm_dv, c]
        if yc.min() < yc.max():
            a3 = roc_auc_score(yc, dv_11_3f[rm_dv, c])
            a5 = roc_auc_score(yc, dv_11_5f[rm_dv, c])
            ae = roc_auc_score(yc, dv_15_3f[rm_dv, c])
            dm11_3.append(a3); dm11_5.append(a5); dm15_3.append(ae)
            print(f"  {d:36s} (sup={int(yc.sum()):3d}): Exp11_3F={a3:.4f} | Exp11_5F={a5:.4f} | Exp15_3F={ae:.4f} ({ae-a5:+.4f} vs 5F)")
    print(f"  --> MEAN DEV RISKY AUC: Exp11_3F={np.mean(dm11_3):.4f} | Exp11_5F={np.mean(dm11_5):.4f} | Exp15_3F={np.mean(dm15_3):.4f}")

    # 3. Strict nested 3-Fold OOF Jaccard on the 342 scenarios (fit decoder + shift strictly on other 2 folds)
    def fit_shift(nli_a, nli_b, mask_idx: np.ndarray, alpha: float) -> np.ndarray:
        rm = oof4[mask_idx, nmh_idx] < 0.5
        bl = (1.0 - alpha) * nli_a + alpha * nli_b
        sh = np.zeros(len(HARM), dtype=np.float32)
        for c in range(len(HARM)):
            if c == nmh_idx:
                continue
            m11 = float(np.mean(logit(nli_a[rm, c])))
            mb = float(np.mean(logit(bl[rm, c])))
            sh[c] = float(np.clip(-1.2 + (m11 - mb), -2.8, 0.2))
        return sh

    # Map global idx -> fold15 predictions cleanly for Folds 0, 1, 2
    oof15_full = e11["oof_nli"].copy()
    for f, z in enumerate(fold_data):
        oof15_full[z["va_idx"]] = z["va_probs"]

    def eval_oof_342(alpha: float, w: float = 0.20) -> List[List[str]]:
        preds_342 = []
        for f in (0, 1, 2):
            va_i = splits[f][1]
            tr_i = np.concatenate([splits[j][1] for j in (0, 1, 2) if j != f])
            sh = fit_shift(e11["oof_nli"][tr_i], oof15_full[tr_i], tr_i, alpha)
            loc_tr = apply_cand23(oof4[tr_i], (1.0 - alpha) * e11["oof_nli"][tr_i] + alpha * oof15_full[tr_i], sh, nmh_idx, w)
            loc_va = apply_cand23(oof4[va_i], (1.0 - alpha) * e11["oof_nli"][va_i] + alpha * oof15_full[va_i], sh, nmh_idx, w)
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(loc_tr, [true_tr[int(k)] for k in tr_i])
            preds_342.extend(dec.predict(loc_va))
        return preds_342

    true_342 = [true_tr[int(k)] for f in (0, 1, 2) for k in splits[f][1]]
    preds_4_342 = []
    for f in (0, 1, 2):
        va_i = splits[f][1]
        tr_i = np.concatenate([splits[j][1] for j in (0, 1, 2) if j != f])
        dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof4[tr_i], [true_tr[int(k)] for k in tr_i])
        preds_4_342.extend(dec.predict(oof4[va_i]))

    print(f"\n=== 3. STRICT NESTED OUT-OF-FOLD JACCARD ON FOLDS 0,1,2 ({len(true_342)} scenarios) ===")
    print(row_str("4-Source Local baseline", true_342, preds_4_342, NMH, PRIV, SEC))
    print(row_str("+ Exp11 (Folds 0,1,2)", true_342, eval_oof_342(0.0, 0.20), NMH, PRIV, SEC))
    print(row_str("+ Exp15 (Folds 0,1,2 Calibrated)", true_342, eval_oof_342(1.0, 0.20), NMH, PRIV, SEC))
    print(row_str("+ 50/50 Exp11+Exp15 (Folds 0,1,2)", true_342, eval_oof_342(0.5, 0.20), NMH, PRIV, SEC))

    # Shift fitted strictly on Folds 0..2 OOF (no Dev peeking!)
    sh_15_global = fit_shift(oof11_3f, oof15_3f, va_all, 1.0)
    sh_50_global = fit_shift(oof11_3f, oof15_3f, va_all, 0.5)
    sh_hyb_global = fit_shift(e11["oof_nli"], oof15_full, np.arange(len(train_ex)), 1.0)

    print("\n=== 4. PURE-LOCAL ZERO-API DEVELOPMENT CHECK (N=143) ===")
    pr_l4 = bundle["dec_2a"].predict(dv4)
    pr_l11_3 = bundle["dec_2a"].predict(apply_cand23(dv4, dv_11_3f, -1.2, nmh_idx, 0.20))
    pr_l11_5 = bundle["dec_2a"].predict(apply_cand23(dv4, dv_11_5f, -1.2, nmh_idx, 0.20))
    pr_l15_3 = bundle["dec_2a"].predict(apply_cand23(dv4, dv_15_3f, sh_15_global, nmh_idx, 0.20))
    pr_l50 = bundle["dec_2a"].predict(apply_cand23(dv4, 0.5 * dv_11_5f + 0.5 * dv_15_3f, sh_50_global, nmh_idx, 0.20))
    pr_lhyb = bundle["dec_2a"].predict(apply_cand23(dv4, dv_hyb_5f, sh_hyb_global, nmh_idx, 0.20))
    print(row_str("L0. Local 4-Source baseline", true_dv, pr_l4, NMH, PRIV, SEC))
    print(row_str("L1. + Exp11 (3 Folds 0,1,2)", true_dv, pr_l11_3, NMH, PRIV, SEC))
    print(row_str("L2. + Exp11 (All 5 Folds)", true_dv, pr_l11_5, NMH, PRIV, SEC))
    print(row_str("L3. + Exp15 (3 Folds 0,1,2 Calib)", true_dv, pr_l15_3, NMH, PRIV, SEC))
    print(row_str("L4. + 50/50 Exp11_5F + Exp15_3F", true_dv, pr_l50, NMH, PRIV, SEC))
    print(row_str("L5. + Hybrid 5F (Exp15 F0..2 + Exp11 F3..4)", true_dv, pr_lhyb, NMH, PRIV, SEC))

    print("\n=== 5. INSIDE BEST_08403 (CACHED GROQ+QWEN + LOCAL, N=143 DEV) ===")
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def run_dev(loc_dv: np.ndarray) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = bundle["dec_2a"].predict(dp_p)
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

    pr_b0 = run_dev(dv4)
    pr_b11_3 = run_dev(apply_cand23(dv4, dv_11_3f, -1.2, nmh_idx, 0.20))
    pr_b11_5 = run_dev(apply_cand23(dv4, dv_11_5f, -1.2, nmh_idx, 0.20))
    pr_b15_3 = run_dev(apply_cand23(dv4, dv_15_3f, sh_15_global, nmh_idx, 0.20))
    pr_b50 = run_dev(apply_cand23(dv4, 0.5 * dv_11_5f + 0.5 * dv_15_3f, sh_50_global, nmh_idx, 0.20))
    pr_bhyb = run_dev(apply_cand23(dv4, dv_hyb_5f, sh_hyb_global, nmh_idx, 0.20))

    print(row_str("F0. best_08403 (no NLI)", true_dv, pr_b0, NMH, PRIV, SEC))
    print(row_str("F1. + Exp11 (3 Folds 0,1,2)", true_dv, pr_b11_3, NMH, PRIV, SEC))
    print(row_str("F2. Locked Baseline 0.8508 (Exp11 5F)", true_dv, pr_b11_5, NMH, PRIV, SEC))
    print(row_str("F3. + Exp15 (3 Folds 0,1,2 Calib)", true_dv, pr_b15_3, NMH, PRIV, SEC))
    print(row_str("F4. + 50/50 Exp11_5F + Exp15_3F", true_dv, pr_b50, NMH, PRIV, SEC))
    print(row_str("F5. + Hybrid 5F (Exp15 F0..2 + Exp11 F3..4)", true_dv, pr_bhyb, NMH, PRIV, SEC))

    print("\n=== 6. EXACT ROW CHANGES: Baseline 0.8508 (F2) vs Exp15 3-Fold (F3) & Hybrid 5F (F5) ===")
    for i, ex in enumerate(dev_ex):
        if set(pr_b11_5[i]) != set(pr_b15_3[i]) or set(pr_b11_5[i]) != set(pr_bhyb[i]):
            print(
                f"  {ex.example_id}: Gold={true_dv[i]} | 0.8508={pr_b11_5[i]} ({jacc(true_dv[i], pr_b11_5[i]):.2f}) | "
                f"Exp15_3F={pr_b15_3[i]} ({jacc(true_dv[i], pr_b15_3[i]):.2f}) | Hyb5F={pr_bhyb[i]} ({jacc(true_dv[i], pr_bhyb[i]):.2f})"
            )

    print("\n=== 7. EXACT ROW CHANGES: Pure-Local Exp11 5F (L2) vs Exp15 3F (L3) ===")
    for i, ex in enumerate(dev_ex):
        if set(pr_l11_5[i]) != set(pr_l15_3[i]):
            print(
                f"  {ex.example_id}: Gold={true_dv[i]} | Exp11_5F={pr_l11_5[i]} ({jacc(true_dv[i], pr_l11_5[i]):.2f}) -> "
                f"Exp15_3F={pr_l15_3[i]} ({jacc(true_dv[i], pr_l15_3[i]):.2f})"
            )


if __name__ == "__main__":
    main()
