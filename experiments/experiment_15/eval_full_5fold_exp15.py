"""Full 5-Fold Evaluation of Experiment 15 Option 1 (Pure Local & best_08403 Integration) + Strict Nested OOF Validation."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP14_DIR = ROOT_DIR / "experiments" / "experiment_14"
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


def stats_line(label: str, true_sets: List[List[str]], pred_sets: List[List[str]], nmh: str, priv: str, sec: str) -> str:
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
    dp = _load_isolated("exp03_dp_15f", EXP03_DIR / "data_prep.py", EXP03_DIR)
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
    e15 = np.load(OUT_DIR / "exp15_opt1_5fold_oof_dev.npz")
    ls_npz = OUT_DIR / "exp15_local_sense_dev143.npz"

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)

    oof4 = sig["oof_4src"]
    dv4 = sig["dev_4src"]
    oof_nli11 = e11["oof_nli"]
    oof_nli15 = e15["oof_nli"]
    dev_nli11 = e11["dev_nli"]
    dev_nli15 = e15["dev_nli"]

    tr_rm = Y_tr[:, nmh_idx] < 0.5
    dv_rm = Y_dv[:, nmh_idx] < 0.5

    print("=== 1. FULL 5-FOLD RISKY-ONLY PER-DOMAIN ROC-AUC ON OUT-OF-FOLD (319 risky / 568) ===")
    m11, m15 = [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_tr[tr_rm, c]
        if yc.min() < yc.max():
            a11 = roc_auc_score(yc, oof_nli11[tr_rm, c])
            a15 = roc_auc_score(yc, oof_nli15[tr_rm, c])
            m11.append(a11); m15.append(a15)
            print(f"  {d:36s} (sup={int(yc.sum()):3d}): Exp11_5F={a11:.4f} | Exp15_5F={a15:.4f} ({a15-a11:+.4f})")
    print(f"  --> MEAN 5-FOLD OOF RISKY AUC: Exp11_5F={np.mean(m11):.4f} | Exp15_5F={np.mean(m15):.4f}")

    print("\n=== 2. FULL 5-FOLD RISKY-ONLY PER-DOMAIN ROC-AUC ON DEVELOPMENT (78 risky / 143) ===")
    dm11, dm15 = [], []
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        yc = Y_dv[dv_rm, c]
        if yc.min() < yc.max():
            a11 = roc_auc_score(yc, dev_nli11[dv_rm, c])
            a15 = roc_auc_score(yc, dev_nli15[dv_rm, c])
            dm11.append(a11); dm15.append(a15)
            print(f"  {d:36s} (sup={int(yc.sum()):3d}): Exp11_5F={a11:.4f} | Exp15_5F={a15:.4f} ({a15-a11:+.4f})")
    print(f"  --> MEAN 5-FOLD DEV RISKY AUC: Exp11_5F={np.mean(dm11):.4f} | Exp15_5F={np.mean(dm15):.4f}")

    # 3. Strict nested 5-fold Out-of-Fold decoder + shift calibration (zero Dev peeking!)
    def nested_oof_eval(loc_fn) -> Tuple[List[List[str]], float]:
        preds: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_idx, va_idx in splits:
            loc_mat = loc_fn(tr_idx, va_idx)
            dec_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(loc_mat[tr_idx], [true_tr[int(k)] for k in tr_idx])
            va_p = dec_f.predict(loc_mat[va_idx])
            for pos, idx in enumerate(va_idx):
                preds[int(idx)] = va_p[pos]
        j = float(np.mean([jacc(g, p) for g, p in zip(true_tr, preds)]))
        return preds, j

    def fit_shift_on(tr_idx: np.ndarray, alpha_15: float) -> np.ndarray:
        rm = (oof4[tr_idx, nmh_idx] < 0.50)
        blend = (1.0 - alpha_15) * oof_nli11 + alpha_15 * oof_nli15
        sh = np.zeros(len(HARM), dtype=np.float32)
        for c in range(len(HARM)):
            if c == nmh_idx:
                continue
            m11 = float(np.mean(logit(oof_nli11[tr_idx][rm, c])))
            mb = float(np.mean(logit(blend[tr_idx][rm, c])))
            sh[c] = float(np.clip(-1.2 + (m11 - mb), -2.8, 0.2))
        return sh

    print("\n=== 3. STRICT NESTED 5-FOLD PURE-LOCAL OUT-OF-FOLD BENCHMARK (N=568) ===")
    p_oof_4, _ = nested_oof_eval(lambda tr_i, va_i: oof4)
    p_oof_11, _ = nested_oof_eval(lambda tr_i, va_i: apply_cand23_vec(oof4, oof_nli11, -1.2, nmh_idx, 0.20))
    print(stats_line("4-Source Local baseline (OOF 568)", true_tr, p_oof_4, NMH, PRIV, SEC))
    print(stats_line("+ Exp11 5-Fold cand23 (OOF 568)", true_tr, p_oof_11, NMH, PRIV, SEC))

    best_alpha, best_w, best_oof_j = 0.0, 0.20, -1.0
    for alpha in (0.25, 0.50, 0.75, 1.00):
        for w in (0.20, 0.25, 0.30):
            def make_loc(tr_i, va_i, a=alpha, ww=w):
                sh = fit_shift_on(tr_i, a)
                bl = (1.0 - a) * oof_nli11 + a * oof_nli15
                return apply_cand23_vec(oof4, bl, sh, nmh_idx, ww)
            p_o, j_o = nested_oof_eval(make_loc)
            print(stats_line(f"+ Blend a15={alpha:.2f} w={w:.2f} (OOF 568)", true_tr, p_o, NMH, PRIV, SEC))
            if j_o > best_oof_j:
                best_oof_j, best_alpha, best_w = j_o, alpha, w

    # Strict OOF-selected shift on ALL 568 training rows (zero Dev access!) for Development test
    global_shift_15 = fit_shift_on(np.arange(len(train_ex)), 1.00)
    global_shift_best = fit_shift_on(np.arange(len(train_ex)), best_alpha)
    dev_blend_best = (1.0 - best_alpha) * dev_nli11 + best_alpha * dev_nli15
    dev_blend_50 = 0.50 * dev_nli11 + 0.50 * dev_nli15
    global_shift_50 = fit_shift_on(np.arange(len(train_ex)), 0.50)

    print(f"\n  --> Strict OOF Winner: alpha_exp15={best_alpha:.2f}, w={best_w:.2f} (OOF J2a={best_oof_j:.4f})")

    print("\n=== 4. PURE-LOCAL ZERO-API DEVELOPMENT EVALUATION (N=143) ===")
    pr_l4 = bundle["dec_2a"].predict(dv4)
    pr_l11 = bundle["dec_2a"].predict(apply_cand23_vec(dv4, dev_nli11, -1.2, nmh_idx, 0.20))
    pr_l15 = bundle["dec_2a"].predict(apply_cand23_vec(dv4, dev_nli15, global_shift_15, nmh_idx, 0.20))
    pr_l50 = bundle["dec_2a"].predict(apply_cand23_vec(dv4, dev_blend_50, global_shift_50, nmh_idx, 0.20))
    pr_lwin = bundle["dec_2a"].predict(apply_cand23_vec(dv4, dev_blend_best, global_shift_best, nmh_idx, best_w))
    print(stats_line("L0. Local 4-Source alone", true_dv, pr_l4, NMH, PRIV, SEC))
    print(stats_line("L1. + Exp11 5-Fold (cand23)", true_dv, pr_l11, NMH, PRIV, SEC))
    print(stats_line("L2. + Exp15 5-Fold Calib (cand23)", true_dv, pr_l15, NMH, PRIV, SEC))
    print(stats_line("L3. + 50/50 Exp11+Exp15 5-Fold", true_dv, pr_l50, NMH, PRIV, SEC))
    print(stats_line(f"L4. + OOF Winner (a={best_alpha:.2f}, w={best_w:.2f})", true_dv, pr_lwin, NMH, PRIV, SEC))

    if ls_npz.exists():
        z_ls = np.load(ls_npz)
        pr_ls11 = bundle["dec_2a"].predict(apply_cand23_vec(dv4, z_ls["nli11_ls"], -1.2, nmh_idx, 0.20))
        print(stats_line("L5. Option 2 MiniLM LocalSense + Exp11", true_dv, pr_ls11, NMH, PRIV, SEC))

    print("\n=== 5. FULL BEST_08403 (WITH CACHED GROQ+QWEN) DEVELOPMENT EVALUATION (N=143) ===")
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

    pr_08403 = run_dev(dv4)
    pr_08508 = run_dev(apply_cand23_vec(dv4, dev_nli11, -1.2, nmh_idx, 0.20))
    pr_f15 = run_dev(apply_cand23_vec(dv4, dev_nli15, global_shift_15, nmh_idx, 0.20))
    pr_f50 = run_dev(apply_cand23_vec(dv4, dev_blend_50, global_shift_50, nmh_idx, 0.20))
    pr_fwin = run_dev(apply_cand23_vec(dv4, dev_blend_best, global_shift_best, nmh_idx, best_w))

    print(stats_line("F0. best_08403 (no NLI)", true_dv, pr_08403, NMH, PRIV, SEC))
    print(stats_line("F1. Locked Baseline 0.8508 (Exp11 5F)", true_dv, pr_08508, NMH, PRIV, SEC))
    print(stats_line("F2. + Exp15 5-Fold Calib (cand23)", true_dv, pr_f15, NMH, PRIV, SEC))
    print(stats_line("F3. + 50/50 Exp11+Exp15 5-Fold", true_dv, pr_f50, NMH, PRIV, SEC))
    print(stats_line(f"F4. + OOF Winner (a={best_alpha:.2f}, w={best_w:.2f})", true_dv, pr_fwin, NMH, PRIV, SEC))

    print("\n=== 6. DEV ROW DIFFS: L1 (Exp11 Pure Local) vs L2 (Exp15 5-Fold Pure Local) ===")
    for i, ex in enumerate(dev_ex):
        if set(pr_l11[i]) != set(pr_l15[i]):
            print(f"  {ex.example_id}: Gold={true_dv[i]} | Exp11={pr_l11[i]} ({jacc(true_dv[i], pr_l11[i]):.2f}) -> Exp15_5F={pr_l15[i]} ({jacc(true_dv[i], pr_l15[i]):.2f})")

    print("\n=== 7. DEV ROW DIFFS: F1 (Baseline 0.8508) vs F3 (50/50 Exp11+Exp15 5-Fold) ===")
    for i, ex in enumerate(dev_ex):
        if set(pr_08508[i]) != set(pr_f50[i]):
            print(f"  {ex.example_id}: Gold={true_dv[i]} | 0.8508={pr_08508[i]} ({jacc(true_dv[i], pr_08508[i]):.2f}) -> F3={pr_f50[i]} ({jacc(true_dv[i], pr_f50[i]):.2f})")


if __name__ == "__main__":
    main()
