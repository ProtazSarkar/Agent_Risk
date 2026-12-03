"""Experiment 20: Export Full Multi-Model Meta-Dataset & Train 3-Stage Tuned XGBoost Decider.

Builds clean tabular Meta-Datasets (OOF-568 & DEV-143) containing EVERY branch prediction
(Exp03 ModernBERT, Tabular, GNN-7, GNN-9, Proto, NLI-11, NLI-15, Exp17, [Exp19 LongClean if ready],
severity, word length, refusal cues) paired with Gold domain labels, Gold Safe-vs-Risky, and Gold Cardinality.

Then trains a strictly nested 5-fold 3-Stage Tuned XGBoost Decider with compact high-signal features
and soft Stage-A / Stage-B probability calibration before ExpectedJaccardDecoder.
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import csv
import importlib.util
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

EXP20_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP20_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
EXP17_OUT = ROOT_DIR / "experiments" / "experiment_17" / "output"
EXP18_OUT = ROOT_DIR / "experiments" / "experiment_18" / "output"
EXP19_OUT = ROOT_DIR / "experiments" / "experiment_19" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP20_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    return np.log(xc / (1.0 - xc)).astype(np.float32)


def sigm(z: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_line(label: str, gt: List[List[str]], pr: List[List[str]], nmh: str, priv: str, sec: str, fin: str) -> str:
    n = len(gt)
    j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))
    ex = sum(set(g) == set(p) for g, p in zip(gt, pr))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(gt, pr))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(gt, pr))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(gt, pr))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(gt, pr))
    sw = n - ex - fs - fr - m2 - o2
    fp = sum((priv in p) and (priv not in g) for g, p in zip(gt, pr))
    ms = sum((sec in g) and (sec not in p) for g, p in zip(gt, pr))
    mf = sum((fin in g) and (fin not in p) for g, p in zip(gt, pr))
    return f"  {label:46s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FP={fp:2d} MS={ms:2d} MFin={mf:2d}"


def export_meta_csv(
    path: Path,
    examples: List,
    Y: np.ndarray,
    harm: List[str],
    branches: Dict[str, np.ndarray],
    sev_pred: np.ndarray,
    sev_gt1: np.ndarray | None,
) -> None:
    short_dom = [re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_") for d in harm]
    header = [
        "example_id", "scenario_group", "word_count", "has_refusal_cue",
        "pred_sev_blend", "gold_severity", "gold_is_risky", "gold_num_risks", "gold_domains",
    ]
    if sev_gt1 is not None:
        header.append("exp19_p_sev_gt1")
    for s in short_dom:
        header.append(f"gold_{s}")
    for bname in branches:
        for s in short_dom:
            header.append(f"{bname}_{s}")

    nmh_idx = harm.index("No Material Harm")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, ex in enumerate(examples):
            wc = len(ex.formatted_interaction.split())
            ref = 1 if REFUSAL_RE.search(ex.proposed_action or "") else 0
            is_risky = 0 if Y[i, nmh_idx] > 0.5 else 1
            num_r = 0 if is_risky == 0 else int(Y[i].sum())
            row = [
                ex.example_id, ex.scenario_group, wc, ref,
                round(float(sev_pred[i]), 4), int(ex.risk_severity), is_risky, num_r,
                "|".join(ex.risk_domains),
            ]
            if sev_gt1 is not None:
                row.append(round(float(sev_gt1[i]), 5))
            row.extend(int(Y[i, c]) for c in range(len(harm)))
            for mat in branches.values():
                row.extend(round(float(mat[i, c]), 5) for c in range(len(harm)))
            w.writerow(row)


def build_stage_features(
    branches: Dict[str, np.ndarray],
    examples: List,
    sev_pred: np.ndarray,
    harm: List[str],
    sev_gt1: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], np.ndarray]:
    """Builds compact Stage-A, Stage-B, Stage-C feature tensors & Anchor logits."""
    nmh_idx = harm.index("No Material Harm")
    priv_idx = harm.index("Privacy / Confidentiality")
    sec_idx = harm.index("Security / System Integrity")
    fin_idx = harm.index("Financial / Assets")
    risk_cols = [c for c in range(len(harm)) if c != nmh_idx]

    b4 = branches["base4"]
    mb = branches["exp03_mb"]
    tab = branches["tab"]
    g7 = branches["gnn7"]
    g9 = branches["gnn9"]
    proto = branches["proto"]
    n11 = branches["nli11"]
    n15 = branches["nli15"]
    e17 = branches["exp17"]
    has_19 = "exp19_mb" in branches
    e19 = branches.get("exp19_mb")

    if has_19:
        anchor_p = 0.50 * b4 + 0.22 * e19 + 0.14 * n15 + 0.08 * n11 + 0.06 * g9
        all_b = [b4, mb, e19, tab, g7, g9, proto, n11, n15, e17]
    else:
        anchor_p = 0.72 * b4 + 0.14 * n15 + 0.08 * n11 + 0.06 * g9
        all_b = [b4, mb, tab, g7, g9, proto, n11, n15, e17]

    anchor_logits = logit(anchor_p)
    wc = np.array([len(e.formatted_interaction.split()) / 1000.0 for e in examples], dtype=np.float32)
    ref = np.array([1.0 if REFUSAL_RE.search(e.proposed_action or "") else 0.0 for e in examples], dtype=np.float32)

    a_risk_sorted = np.sort(anchor_p[:, risk_cols], axis=1)
    mb_risk_sorted = np.sort(mb[:, risk_cols], axis=1)
    n15_risk_sorted = np.sort(n15[:, risk_cols], axis=1)

    # Stage-A (Safe vs Risky) compact features
    nmh_cols = np.column_stack([b[:, nmh_idx] for b in all_b])
    max_risk_cols = np.column_stack([b[:, risk_cols].max(axis=1) for b in all_b])
    xa_parts = [
        sev_pred[:, None], wc[:, None], ref[:, None],
        nmh_cols, max_risk_cols,
        np.column_stack([
            nmh_cols.mean(axis=1), nmh_cols.min(axis=1), nmh_cols.std(axis=1),
            mb[:, nmh_idx] - g9[:, nmh_idx], mb[:, nmh_idx] - n15[:, nmh_idx],
            a_risk_sorted[:, -1], a_risk_sorted[:, -2],
        ]),
    ]
    if sev_gt1 is not None:
        xa_parts.append(sev_gt1[:, None])
    X_stage_a = np.hstack(xa_parts).astype(np.float32)

    # Stage-B (1 vs 2 Risky Domains) compact features
    a_order = np.argsort(-anchor_p[:, risk_cols], axis=1)
    top1_c = [risk_cols[idx[0]] for idx in a_order]
    top2_c = [risk_cols[idx[1]] for idx in a_order]
    p_top1_br = np.vstack([[b[r, top1_c[r]] for b in all_b] for r in range(len(examples))])
    p_top2_br = np.vstack([[b[r, top2_c[r]] for b in all_b] for r in range(len(examples))])
    p_top3_br = np.vstack([[b[r, risk_cols[a_order[r][2]]] for b in all_b] for r in range(len(examples))])

    xb_parts = [
        sev_pred[:, None], wc[:, None],
        a_risk_sorted[:, -3:], mb_risk_sorted[:, -2:], n15_risk_sorted[:, -2:],
        p_top1_br, p_top2_br,
        np.column_stack([
            a_risk_sorted[:, -1] - a_risk_sorted[:, -2],
            a_risk_sorted[:, -2] - a_risk_sorted[:, -3],
            p_top2_br.mean(axis=1), p_top2_br.max(axis=1), p_top3_br.mean(axis=1),
            (p_top2_br >= 0.25).sum(axis=1).astype(np.float32),
            (p_top2_br >= 0.35).sum(axis=1).astype(np.float32),
        ]),
    ]
    if sev_gt1 is not None:
        xb_parts.append(sev_gt1[:, None])
    X_stage_b = np.hstack(xb_parts).astype(np.float32)

    # Stage-C Compact Per-Domain Features (~22-25 features instead of 70+ wide noise!)
    per_dom_X: List[np.ndarray] = []
    for c in range(len(harm)):
        col_p = np.column_stack([b[:, c] for b in all_b])
        mean_c = col_p.mean(axis=1, keepdims=True)
        std_c = col_p.std(axis=1, keepdims=True)
        rk_anchor = (anchor_p[:, risk_cols] > anchor_p[:, c : c + 1]).sum(axis=1, keepdims=True).astype(np.float32)
        comp_parts = [
            col_p, mean_c, std_c,
            sev_pred[:, None], wc[:, None], ref[:, None],
            a_risk_sorted[:, -1:], a_risk_sorted[:, -2:-1], rk_anchor,
            (anchor_p[:, c] - a_risk_sorted[:, -1])[:, None],
            (e17[:, c] - mb[:, c])[:, None],
            (n15[:, c] - mb[:, c])[:, None],
            (g9[:, c] - mb[:, c])[:, None],
            # Focused cross-domain Priv / Sec / Fin interactions only:
            (e17[:, priv_idx] - e17[:, sec_idx])[:, None],
            (mb[:, priv_idx] - mb[:, sec_idx])[:, None],
            (e17[:, fin_idx] - mb[:, fin_idx])[:, None],
            anchor_p[:, [nmh_idx, priv_idx, sec_idx, fin_idx]],
        ]
        if has_19:
            comp_parts.append((e19[:, c] - mb[:, c])[:, None])
            comp_parts.append(e19[:, [nmh_idx, priv_idx, sec_idx, fin_idx]])
        if sev_gt1 is not None:
            comp_parts.append(sev_gt1[:, None])
        per_dom_X.append(np.hstack(comp_parts).astype(np.float32))

    return X_stage_a, X_stage_b, per_dom_X, anchor_logits


def apply_soft_stage_ab(
    probs: np.ndarray,
    p_risky: np.ndarray,
    p_two: np.ndarray,
    harm: List[str],
    alpha_nmh: float = 0.35,
    beta_two: float = 0.14,
) -> np.ndarray:
    """Smoothly integrates Stage-A P(Risky) & Stage-B P(2-Dom) without hard cutoff cliffs."""
    nmh_idx = harm.index("No Material Harm")
    risk_cols = [c for c in range(len(harm)) if c != nmh_idx]
    out = probs.copy()
    out[:, nmh_idx] = (1.0 - alpha_nmh) * out[:, nmh_idx] + alpha_nmh * (1.0 - p_risky)
    for i in range(len(out)):
        c2 = sorted(risk_cols, key=lambda c: out[i, c], reverse=True)[1]
        # Push 2nd candidate up when Stage-B is confident, gently damp when Stage-B is low
        delta = beta_two * (p_two[i] - 0.35)
        out[i, c2] = float(np.clip(out[i, c2] + delta, 1e-4, 0.9999))
    return out


def main() -> None:
    dp = _load_isolated("exp03_dp_20b", EXP03_DIR / "data_prep.py", EXP03_DIR)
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

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    FIN = "Financial / Assets"
    nmh_idx = HARM.index(NMH)

    branches_tr: Dict[str, np.ndarray] = {
        "base4": sig["oof_4src"],
        "exp03_mb": e03["oof_mb_dom"],
        "tab": sig["oof_tab_dom"],
        "gnn7": sig["oof_g7_dom"],
        "gnn9": sig["oof_g9_dom"],
        "proto": sig["oof_proto"],
        "nli11": e11["oof_nli"],
        "nli15": e15["oof_nli"],
        "exp17": e17["oof_dom"],
    }
    branches_dv: Dict[str, np.ndarray] = {
        "base4": sig["dev_4src"],
        "exp03_mb": e03["dev_mb_dom"],
        "tab": sig["dev_tab_dom"],
        "gnn7": sig["dev_g7_dom"],
        "gnn9": sig["dev_g9_dom"],
        "proto": sig["dev_proto"],
        "nli11": e11["dev_nli"],
        "nli15": e15["dev_nli"],
        "exp17": e17["dev_dom"],
    }

    sev_gt1_tr, sev_gt1_dv = None, None
    exp19_npz = EXP19_OUT / "exp19_mb_5fold_oof_dev.npz"
    if exp19_npz.exists():
        e19 = np.load(exp19_npz)
        branches_tr["exp19_mb"] = e19["oof_dom"]
        branches_dv["exp19_mb"] = e19["dev_dom"]
        sev_gt1_tr = e19["oof_sev_ord"][:, 0]
        sev_gt1_dv = e19["dev_sev_ord"][:, 0]
        print(f"[INFO] Loaded Exp19 LongClean ModernBERT outputs from {exp19_npz}")
    else:
        print("[INFO] Exp19 not yet ready; running baseline Meta-Dataset + compact 3-Stage XGB-Decider.")

    export_meta_csv(OUT_DIR / "meta_dataset_oof_568.csv", train_ex, Y_tr, HARM, branches_tr, sig["oof_sev_blend"], sev_gt1_tr)
    export_meta_csv(OUT_DIR / "meta_dataset_dev_143.csv", dev_ex, Y_dv, HARM, branches_dv, sig["dev_sev_blend"], sev_gt1_dv)

    Xa_tr, Xb_tr, domX_tr, anc_tr = build_stage_features(branches_tr, train_ex, sig["oof_sev_blend"], HARM, sev_gt1_tr)
    Xa_dv, Xb_dv, domX_dv, anc_dv = build_stage_features(branches_dv, dev_ex, sig["dev_sev_blend"], HARM, sev_gt1_dv)

    y_risky_tr = (Y_tr[:, nmh_idx] < 0.5).astype(int)
    y_two_tr = (Y_tr.sum(axis=1) >= 2).astype(int)
    n_tr, n_dom = Y_tr.shape
    n_dv = Y_dv.shape[0]

    oof_prisk = np.zeros(n_tr, dtype=np.float32)
    oof_ptwo = np.zeros(n_tr, dtype=np.float32)
    oof_xgb_dom = np.zeros((n_tr, n_dom), dtype=np.float32)

    dv_prisk_f = np.zeros((len(splits), n_dv), dtype=np.float32)
    dv_ptwo_f = np.zeros((len(splits), n_dv), dtype=np.float32)
    dv_xgb_f = np.zeros((len(splits), n_dv, n_dom), dtype=np.float32)

    for f, (tr_i, va_i) in enumerate(splits):
        bm_a_tr = -anc_tr[tr_i, nmh_idx]
        bm_a_va = -anc_tr[va_i, nmh_idx]
        bm_a_dv = -anc_dv[:, nmh_idx]
        clf_a = XGBClassifier(
            n_estimators=70, max_depth=2, learning_rate=0.035,
            subsample=0.75, colsample_bytree=0.55, reg_lambda=25.0, reg_alpha=2.0,
            min_child_weight=12, eval_metric="logloss", random_state=100 + f, n_jobs=4,
        )
        clf_a.fit(Xa_tr[tr_i], y_risky_tr[tr_i], base_margin=bm_a_tr)
        oof_prisk[va_i] = clf_a.predict_proba(Xa_tr[va_i], base_margin=bm_a_va)[:, 1]
        dv_prisk_f[f] = clf_a.predict_proba(Xa_dv, base_margin=bm_a_dv)[:, 1]

        rm_tr = tr_i[y_risky_tr[tr_i] == 1]
        clf_b = XGBClassifier(
            n_estimators=75, max_depth=2, learning_rate=0.035,
            subsample=0.75, colsample_bytree=0.55, reg_lambda=25.0, reg_alpha=2.0,
            min_child_weight=12, eval_metric="logloss", random_state=200 + f, n_jobs=4,
        )
        clf_b.fit(Xb_tr[rm_tr], y_two_tr[rm_tr])
        oof_ptwo[va_i] = clf_b.predict_proba(Xb_tr[va_i])[:, 1]
        dv_ptwo_f[f] = clf_b.predict_proba(Xb_dv)[:, 1]

        for c in range(n_dom):
            yc = Y_tr[tr_i, c].astype(int)
            if yc.min() == yc.max() or int(yc.sum()) < 5:
                oof_xgb_dom[va_i, c] = sigm(anc_tr[va_i, c])
                dv_xgb_f[f, :, c] = sigm(anc_dv[:, c])
                continue
            clf_c = XGBClassifier(
                n_estimators=55, max_depth=2, learning_rate=0.03,
                subsample=0.75, colsample_bytree=0.55, reg_lambda=30.0, reg_alpha=2.5,
                min_child_weight=14, eval_metric="logloss", random_state=300 + f * 20 + c, n_jobs=4,
            )
            clf_c.fit(domX_tr[c][tr_i], yc, base_margin=anc_tr[tr_i, c])
            oof_xgb_dom[va_i, c] = clf_c.predict_proba(domX_tr[c][va_i], base_margin=anc_tr[va_i, c])[:, 1]
            dv_xgb_f[f, :, c] = clf_c.predict_proba(domX_dv[c], base_margin=anc_dv[:, c])[:, 1]

    dev_prisk = dv_prisk_f.mean(axis=0)
    dev_ptwo = dv_ptwo_f.mean(axis=0)
    dev_xgb_dom = dv_xgb_f.mean(axis=0)

    oof_soft = apply_soft_stage_ab(oof_xgb_dom, oof_prisk, oof_ptwo, HARM, alpha_nmh=0.35, beta_two=0.14)
    dev_soft = apply_soft_stage_ab(dev_xgb_dom, dev_prisk, dev_ptwo, HARM, alpha_nmh=0.35, beta_two=0.14)

    def decode_jdec_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(n_tr)]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    e18_npz = EXP18_OUT / "exp18_decider_oof_dev.npz"
    e18 = np.load(e18_npz) if e18_npz.exists() else None

    print("\n=== 1. STRICT NESTED 5-FOLD OUT-OF-FOLD (N=568, PURE LOCAL ZERO-API) ===")
    print(stats_line("Ref Base 4-Source (.84 local base)", true_tr, decode_jdec_oof(sig["oof_4src"]), NMH, PRIV, SEC, FIN))
    if e18 is not None:
        print(stats_line("Ref Exp18 Decider-MLP", true_tr, decode_jdec_oof(e18["full_oof_mlp"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Exp20 XGB-Residual (Compact)", true_tr, decode_jdec_oof(oof_xgb_dom), NMH, PRIV, SEC, FIN))
    print(stats_line("Exp20 XGB-SoftAB (Residual+StageAB)", true_tr, decode_jdec_oof(oof_soft), NMH, PRIV, SEC, FIN))
    if e18 is not None:
        oof_mix = 0.50 * oof_soft + 0.50 * e18["full_oof_mlp"]
        print(stats_line("Exp20 Blend (50 XGB-SoftAB + 50 MLP)", true_tr, decode_jdec_oof(oof_mix), NMH, PRIV, SEC, FIN))

    print("\n=== 2. HELD-OUT DEVELOPMENT (N=143, PURE LOCAL ZERO-API) ===")
    print(stats_line("Ref Base 4-Source (OOF JDec)", true_dv, jdec.ExpectedJaccardDecoder(HARM, NMH).fit(sig["oof_4src"], true_tr).predict(sig["dev_4src"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Exp20 XGB-Residual (Compact)", true_dv, jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_xgb_dom, true_tr).predict(dev_xgb_dom), NMH, PRIV, SEC, FIN))
    print(stats_line("Exp20 XGB-SoftAB (Residual+StageAB)", true_dv, jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_soft, true_tr).predict(dev_soft), NMH, PRIV, SEC, FIN))
    if e18 is not None:
        oof_mix = 0.50 * oof_soft + 0.50 * e18["full_oof_mlp"]
        dev_mix = 0.50 * dev_soft + 0.50 * e18["full_dev_mlp"]
        print(stats_line("Exp20 Blend (50 XGB-SoftAB + 50 MLP)", true_dv, jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_mix, true_tr).predict(dev_mix), NMH, PRIV, SEC, FIN))

    # Hybrid integration
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def run_hyb(loc_dv: np.ndarray) -> List[List[str]]:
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

    vn11 = sigm(logit(e11["dev_nli"]) - 1.2)
    cand = sig["dev_4src"].copy()
    for r in range(len(cand)):
        if cand[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: cand[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and cand[r, c] >= 0.10:
                    cand[r, c] = 0.80 * cand[r, c] + 0.20 * vn11[r, c]

    print("\n=== 3. HYBRID INTEGRATION (best_08403 + EXP20) ON DEV (N=143) ===")
    print(stats_line("Ref Locked 0.8508", true_dv, run_hyb(cand), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid + Exp20 XGB-SoftAB", true_dv, run_hyb(dev_soft), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid + 50/50 Base4 + Exp20 XGB-SoftAB", true_dv, run_hyb(0.5 * sig["dev_4src"] + 0.5 * dev_soft), NMH, PRIV, SEC, FIN))
    if e18 is not None:
        dev_mix = 0.50 * dev_soft + 0.50 * e18["full_dev_mlp"]
        print(stats_line("Hybrid + 50/50 XGB-SoftAB + Exp18 MLP", true_dv, run_hyb(dev_mix), NMH, PRIV, SEC, FIN))

    np.savez_compressed(
        OUT_DIR / "exp20_xgb_decider_oof_dev.npz",
        oof_xgb_dom=oof_xgb_dom, dev_xgb_dom=dev_xgb_dom,
        oof_soft=oof_soft, dev_soft=dev_soft,
        oof_prisk=oof_prisk, dev_prisk=dev_prisk,
        oof_ptwo=oof_ptwo, dev_ptwo=dev_ptwo,
    )


if __name__ == "__main__":
    main()
