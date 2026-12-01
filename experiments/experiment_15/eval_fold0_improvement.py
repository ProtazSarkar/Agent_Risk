"""Evaluate Fold 0 of Experiment 15 Option 1 vs Experiment 11 & Experiment 13 on OOF Fold 0 and Dev (N=143)."""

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
EXP13_OUT = ROOT_DIR / "experiments" / "experiment_13" / "output"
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
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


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


def apply_risk_only_blend(base: np.ndarray, ver: np.ndarray, nmh_idx: int, w_priv: float = 0.20, w_sec: float = 0.20, w_other: float = 0.15, shift: float = -0.8) -> np.ndarray:
    vn = sigm(logit(ver) + shift)
    out = base.copy()
    for r in range(len(base)):
        if base[r, nmh_idx] < 0.50:
            for c in range(base.shape[1]):
                if c == nmh_idx:
                    continue
                # Domain-1 is Privacy, Domain-2 is Security
                w = w_priv if c == 1 else (w_sec if c == 2 else w_other)
                out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
    return out


def metrics_row(name: str, true_sets: List[List[str]], pred_sets: List[List[str]], nmh: str, priv: str, sec: str) -> str:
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
    return f"  {name:38s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FalsePriv={fp:2d} MissSec={ms:2d}"


def main() -> None:
    dp = _load_isolated("exp03_dp_15e", EXP03_DIR / "data_prep.py", EXP03_DIR)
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
    e13 = np.load(EXP13_OUT / "exp13_fold0_oof_dev.npz")
    e15 = np.load(OUT_DIR / "exp15_opt1_fold0_oof_dev.npz")

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)

    tr_idx, va_idx = splits[0]
    va_true = [true_tr[int(k)] for k in va_idx]
    va_risk_mask = Y_tr[va_idx, nmh_idx] < 0.5
    dv_risk_mask = Y_dv[:, nmh_idx] < 0.5

    p11_va = e11["oof_nli"][va_idx]
    p13_va = e13["va_probs"]
    p15_va = e15["va_probs"]

    d11_f0 = e11["dev_folds"][0]
    d13_f0 = e13["dev_probs"]
    d15_f0 = e15["dev_probs"]

    print("=== 1. RISKY-ONLY PER-DOMAIN ROC-AUC ON FOLD 0 OUT-OF-FOLD (N=61 risky) ===")
    m11, m13, m15 = [], [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_tr[va_idx][va_risk_mask, c]
        if yc.min() < yc.max():
            a11 = roc_auc_score(yc, p11_va[va_risk_mask, c])
            a13 = roc_auc_score(yc, p13_va[va_risk_mask, c])
            a15 = roc_auc_score(yc, p15_va[va_risk_mask, c])
            m11.append(a11); m13.append(a13); m15.append(a15)
            print(f"  {d:36s} (sup={int(yc.sum()):2d}): Exp11={a11:.4f} | Exp13={a13:.4f} | Exp15={a15:.4f} ({a15-a11:+.4f} vs 11, {a15-a13:+.4f} vs 13)")
    print(f"  --> MEAN OOF RISKY AUC: Exp11={np.mean(m11):.4f} | Exp13={np.mean(m13):.4f} | Exp15={np.mean(m15):.4f}")

    print("\n=== 2. RISKY-ONLY PER-DOMAIN ROC-AUC ON DEVELOPMENT (N=78 risky) ===")
    dm11, dm13, dm15 = [], [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_dv[dv_risk_mask, c]
        if yc.min() < yc.max():
            a11 = roc_auc_score(yc, d11_f0[dv_risk_mask, c])
            a13 = roc_auc_score(yc, d13_f0[dv_risk_mask, c])
            a15 = roc_auc_score(yc, d15_f0[dv_risk_mask, c])
            dm11.append(a11); dm13.append(a13); dm15.append(a15)
            print(f"  {d:36s} (sup={int(yc.sum()):2d}): Exp11_F0={a11:.4f} | Exp13_F0={a13:.4f} | Exp15_F0={a15:.4f} ({a15-a11:+.4f} vs 11)")
    print(f"  --> MEAN DEV RISKY AUC: Exp11_F0={np.mean(dm11):.4f} | Exp13_F0={np.mean(dm13):.4f} | Exp15_F0={np.mean(dm15):.4f}")

    print("\n=== 3. PURE LOCAL FOLD 0 OUT-OF-FOLD JACCARD (N=114, strict Fold-0 train-only decoder) ===")
    dec_f0 = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(sig["oof_4src"][tr_idx], [true_tr[int(k)] for k in tr_idx])
    va4 = sig["oof_4src"][va_idx]
    print(metrics_row("4-Source Local baseline", va_true, dec_f0.predict(va4), NMH, PRIV, SEC))
    print(metrics_row("+ Exp11 F0 (cand23)", va_true, dec_f0.predict(apply_cand23(va4, p11_va, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp13 F0 (cand23)", va_true, dec_f0.predict(apply_cand23(va4, p13_va, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp15 F0 (cand23)", va_true, dec_f0.predict(apply_cand23(va4, p15_va, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp13 F0 (all-risk blend s=-0.8)", va_true, dec_f0.predict(apply_risk_only_blend(va4, p13_va, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp15 F0 (all-risk blend s=-0.8)", va_true, dec_f0.predict(apply_risk_only_blend(va4, p15_va, nmh_idx)), NMH, PRIV, SEC))

    print("\n=== 4. INTEGRATED INSIDE best_08403 ON DEVELOPMENT (N=143) ===")
    hp = bundle["hyperparams"]
    dv4 = sig["dev_4src"]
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

    base_08508 = apply_cand23(dv4, e11["dev_nli"], nmh_idx)
    pred_08508 = run_dev(base_08508)
    print(metrics_row("best_08403 (no NLI)", true_dv, run_dev(dv4), NMH, PRIV, SEC))
    print(metrics_row("+ Exp11 Fold 0 (cand23)", true_dv, run_dev(apply_cand23(dv4, d11_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp13 Fold 0 (cand23)", true_dv, run_dev(apply_cand23(dv4, d13_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("+ Exp15 Fold 0 (cand23)", true_dv, run_dev(apply_cand23(dv4, d15_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("Baseline 0.8508 (5F Exp11 cand23)", true_dv, pred_08508, NMH, PRIV, SEC))

    p_mix15 = run_dev(apply_risk_only_blend(base_08508, d15_f0, nmh_idx, 0.25, 0.25, 0.15, -0.9))
    print(metrics_row("0.8508 + Exp15 F0 (all-risk blend)", true_dv, p_mix15, NMH, PRIV, SEC))

    print("\n=== 5. PURE LOCAL (NO GROQ/QWEN) DEVELOPMENT CHECK (N=143) ===")
    print(metrics_row("Local 4-Source alone", true_dv, bundle["dec_2a"].predict(dv4), NMH, PRIV, SEC))
    print(metrics_row("Local 4-Src + Exp11 F0 (cand23)", true_dv, bundle["dec_2a"].predict(apply_cand23(dv4, d11_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("Local 4-Src + Exp13 F0 (cand23)", true_dv, bundle["dec_2a"].predict(apply_cand23(dv4, d13_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("Local 4-Src + Exp15 F0 (cand23)", true_dv, bundle["dec_2a"].predict(apply_cand23(dv4, d15_f0, nmh_idx)), NMH, PRIV, SEC))
    print(metrics_row("Local 4-Src + Exp15 F0 (all-risk)", true_dv, bundle["dec_2a"].predict(apply_risk_only_blend(dv4, d15_f0, nmh_idx)), NMH, PRIV, SEC))

    print("\n=== 6. DEV ROW DIFFS: Baseline 0.8508 vs (0.8508 + Exp15 F0 all-risk) ===")
    for i, ex in enumerate(dev_ex):
        if set(pred_08508[i]) != set(p_mix15[i]):
            j_old = jacc(true_dv[i], pred_08508[i])
            j_new = jacc(true_dv[i], p_mix15[i])
            print(f"  {ex.example_id}: Gold={true_dv[i]} | 0.8508={pred_08508[i]} ({j_old:.2f}) -> +Exp15={p_mix15[i]} ({j_new:.2f})")


if __name__ == "__main__":
    main()
