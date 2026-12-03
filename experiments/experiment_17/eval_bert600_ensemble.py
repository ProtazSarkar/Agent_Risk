"""Evaluate Experiment 17 BERT-600 inside 4-Source Local Ensemble and 0.8508 Hybrid Pipeline."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP17_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP17_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP17_DIR / "output"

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


def apply_cand23(base: np.ndarray, nli: np.ndarray, shift: float, nmh_idx: int, w: float = 0.20) -> np.ndarray:
    vn = sigm(logit(nli) + shift)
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


def fit_meta_stack(
    oof_sources: List[np.ndarray],
    dev_sources: List[np.ndarray],
    Y_tr: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    n_tr, n_dom = Y_tr.shape
    n_dv = dev_sources[0].shape[0]
    oof_out = np.zeros((n_tr, n_dom), dtype=np.float32)
    dev_folds = np.zeros((len(splits), n_dv, n_dom), dtype=np.float32)
    for c in range(n_dom):
        X_tr_c = np.column_stack([s[:, c] for s in oof_sources])
        X_dv_c = np.column_stack([s[:, c] for s in dev_sources])
        for f, (tr_i, va_i) in enumerate(splits):
            y_sub = Y_tr[tr_i, c]
            if y_sub.min() == y_sub.max():
                oof_out[va_i, c] = float(y_sub[0])
                dev_folds[f, :, c] = float(y_sub[0])
            else:
                clf = LogisticRegression(C=1.0, max_iter=1000)
                clf.fit(X_tr_c[tr_i], y_sub)
                oof_out[va_i, c] = clf.predict_proba(X_tr_c[va_i])[:, 1]
                dev_folds[f, :, c] = clf.predict_proba(X_dv_c)[:, 1]
    return oof_out, np.mean(dev_folds, axis=0)


def main() -> None:
    dp = _load_isolated("exp03_dp_17e", EXP03_DIR / "data_prep.py", EXP03_DIR)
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
    e17 = np.load(OUT_DIR / "exp17_bert600_5fold_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)

    oof_mb, dev_mb = e03["oof_mb_dom"], e03["dev_mb_dom"]
    oof_17, dev_17 = e17["oof_dom"], e17["dev_dom"]
    oof_tab, dev_tab = sig["oof_tab_dom"], sig["dev_tab_dom"]
    oof_g7, dev_g7 = sig["oof_g7_dom"], sig["dev_g7_dom"]
    oof_g9, dev_g9 = sig["oof_g9_dom"], sig["dev_g9_dom"]

    oof_base, dev_base = sig["oof_4src"], sig["dev_4src"]
    oof_refit4, dev_refit4 = fit_meta_stack([oof_mb, oof_tab, oof_g7, oof_g9], [dev_mb, dev_tab, dev_g7, dev_g9], Y_tr, splits)
    oof_rep17, dev_rep17 = fit_meta_stack([oof_17, oof_tab, oof_g7, oof_g9], [dev_17, dev_tab, dev_g7, dev_g9], Y_tr, splits)
    oof_b50, dev_b50 = fit_meta_stack([0.5 * oof_mb + 0.5 * oof_17, oof_tab, oof_g7, oof_g9], [0.5 * dev_mb + 0.5 * dev_17, dev_tab, dev_g7, dev_g9], Y_tr, splits)
    oof_5src, dev_5src = fit_meta_stack([oof_mb, oof_17, oof_tab, oof_g7, oof_g9], [dev_mb, dev_17, dev_tab, dev_g7, dev_g9], Y_tr, splits)

    def nested_oof(oof_mat: np.ndarray) -> List[List[str]]:
        preds: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(oof_mat[va_i])
            for pos, idx in enumerate(va_i):
                preds[int(idx)] = vp[pos]
        return preds

    print("=== 1. STRICT NESTED 5-FOLD OOF (N=568) LOCAL ENSEMBLE COMPARISON ===")
    print(stats_line("Base 4-Source (cached oof_4src)", true_tr, nested_oof(oof_base), NMH, PRIV, SEC))
    print(stats_line("Refit 4-Source (Exp03+Tab+G7+G9)", true_tr, nested_oof(oof_refit4), NMH, PRIV, SEC))
    print(stats_line("4-Source w/ Exp17 replacing Exp03", true_tr, nested_oof(oof_rep17), NMH, PRIV, SEC))
    print(stats_line("4-Source w/ 50/50 (Exp03+Exp17)", true_tr, nested_oof(oof_b50), NMH, PRIV, SEC))
    print(stats_line("5-Source (Exp03+Exp17+Tab+G7+G9)", true_tr, nested_oof(oof_5src), NMH, PRIV, SEC))

    print("\n=== 2. PURE-LOCAL DEVELOPMENT (N=143) COMPARISON ===")
    for name, dmat in [
        ("Base 4-Source (cached dev_4src)", dev_base),
        ("Refit 4-Source (Exp03+Tab+G7+G9)", dev_refit4),
        ("4-Source w/ Exp17 replacing Exp03", dev_rep17),
        ("4-Source w/ 50/50 (Exp03+Exp17)", dev_b50),
        ("5-Source (Exp03+Exp17+Tab+G7+G9)", dev_5src),
    ]:
        pr = bundle["dec_2a"].predict(dmat)
        print(stats_line(name, true_dv, pr, NMH, PRIV, SEC))

    print("\n=== 3. FULL HYBRID PIPELINE (0.8508 + EXP11 NLI) ON DEV (N=143) ===")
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

    dev_nli11 = e11["dev_nli"]
    for name, dmat in [
        ("Locked 0.8508 (Base4 + Exp11 NLI)", dev_base),
        ("Refit4 + Exp11 NLI", dev_refit4),
        ("4-Source(Exp17) + Exp11 NLI", dev_rep17),
        ("4-Source(50/50 Exp03+17) + Exp11 NLI", dev_b50),
        ("5-Source(Exp03+17+T+G7+G9) + Exp11 NLI", dev_5src),
    ]:
        pr = run_dev(apply_cand23(dmat, dev_nli11, -1.2, nmh_idx, 0.20))
        print(stats_line(name, true_dv, pr, NMH, PRIV, SEC))


if __name__ == "__main__":
    main()
