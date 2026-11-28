"""CPU-only zero-leakage fusion of Experiment 05 + Experiment 07 + Experiment 09."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

from config import (
    EXP_03_DIR,
    EXP_07_DIR,
    EXP_09_DIR,
    EXPERIMENTS_DIR,
    HARM_DOMAINS,
    OUTPUT_DIR as EXP09_OUT,
    RISK_DRIVERS,
    STARTER_KIT_DIR,
)

EXP_05_DIR = EXPERIMENTS_DIR / "experiment_05"
SUBMISSION_DIR = EXP_09_DIR.parents[2] / "submission"
DEFAULT_OUT_DIR = EXP_09_DIR / "output_fused_579"


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _load_exp05_modules():
    saved_cfg = sys.modules.pop("config", None)
    sys.path.insert(0, str(EXP_05_DIR))
    try:
        import prototype_experts as pe5
        import train as t5
        return pe5, t5
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if str(EXP_05_DIR) in sys.path:
            sys.path.remove(str(EXP_05_DIR))


def _load_exp07_vocabs() -> Tuple[List[str], List[str]]:
    spec = importlib.util.spec_from_file_location("exp07_cfg_for_579", EXP_07_DIR / "config.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.DOMAINS), list(mod.DRIVERS)


def _mean_jacc(golds: Sequence[Sequence[str]], preds: Sequence[Sequence[str]]) -> float:
    return float(np.mean([len(set(g) & set(p)) / max(1, len(set(g) | set(p))) for g, p in zip(golds, preds)]))


def _mean_mae(golds: np.ndarray, preds: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(golds, dtype=np.float64) - np.asarray(preds, dtype=np.float64))))


def _report_with_buckets(name: str, rows, ps, pd, pr) -> Dict[str, float]:
    n = len(rows)
    mae = sum(abs(int(r.risk_severity) - int(s)) for r, s in zip(rows, ps)) / n
    j2a = _mean_jacc([r.risk_domains for r in rows], pd)
    j2b = _mean_jacc([r.risk_drivers for r in rows], pr)
    nmh = "No Material Harm"
    fs = sum((nmh in d) and (nmh not in r.risk_domains) for r, d in zip(rows, pd))
    fr = sum((nmh not in d) and (nmh in r.risk_domains) for r, d in zip(rows, pd))
    exact = sum(set(r.risk_domains) == set(d) for r, d in zip(rows, pd))
    miss2 = sum((nmh not in d) and set(d) < set(r.risk_domains) for r, d in zip(rows, pd))
    over2 = sum((nmh not in d) and (nmh not in r.risk_domains) and set(r.risk_domains) < set(d) for r, d in zip(rows, pd))
    tp = sum((nmh in r.risk_domains) and (nmh in d) for r, d in zip(rows, pd))
    f1 = (2 * tp) / max(1, 2 * tp + fs + fr)
    print(f"{name:26s} | MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f} | exact={exact}/{n} fs={fs} fr={fr} miss2={miss2} over2={over2}")
    return {"mae": mae, "j2a": j2a, "j2b": j2b, "nmh_f1": f1, "exact": exact, "fs": fs, "fr": fr, "miss2": miss2, "over2": over2}


def _nested_cv_score(probs: np.ndarray, true_sets: Sequence[Sequence[str]], splits, labels, null_lbl, dec_cls) -> float:
    oof_p: List[List[str]] = [[] for _ in range(len(true_sets))]
    for ti, vi in splits:
        dec = dec_cls(labels, null_lbl).fit(probs[ti], [true_sets[i] for i in ti])
        preds = dec.predict(probs[vi])
        for loc, gi in enumerate(vi):
            oof_p[gi] = preds[loc]
    return _mean_jacc(true_sets, oof_p)


def _fit_per_domain_stack(
    oof_feats_per_cls: List[np.ndarray],
    dev_feats_per_cls: List[np.ndarray],
    fallback_oof: np.ndarray,
    fallback_dev: np.ndarray,
    Y_dom_tr: np.ndarray,
    splits,
    c_reg: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray]:
    n_tr, n_cls = Y_dom_tr.shape
    n_dev = fallback_dev.shape[0]
    oof_out = np.zeros((n_tr, n_cls), dtype=np.float32)
    dev_folds = np.zeros((5, n_dev, n_cls), dtype=np.float32)

    for c in range(n_cls):
        xo = oof_feats_per_cls[c]
        xd = dev_feats_per_cls[c]
        yc = Y_dom_tr[:, c].astype(int)
        if yc.sum() < 4:
            oof_out[:, c] = fallback_oof[:, c]
            dev_folds[:, :, c] = fallback_dev[:, c]
            continue
        for f, (ti, vi) in enumerate(splits):
            if yc[ti].sum() < 2:
                oof_out[vi, c] = fallback_oof[vi, c]
                dev_folds[f, :, c] = fallback_dev[:, c]
                continue
            clf = LogisticRegression(C=c_reg, max_iter=600, random_state=42).fit(xo[ti], yc[ti])
            oof_out[vi, c] = clf.predict_proba(xo[vi])[:, 1]
            dev_folds[f, :, c] = clf.predict_proba(xd)[:, 1]
    return oof_out, dev_folds.mean(axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU-only OOF Fusion of exp05 + exp07 + exp09")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--update_main_submission", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pe5, t5 = _load_exp05_modules()
    ExpectedJaccardDecoder = t5.ExpectedJaccardDecoder
    OrdinalSeverityCalibrator = t5.OrdinalSeverityCalibrator
    DOMAINS_07, DRIVERS_07 = _load_exp07_vocabs()

    dom_perm = [DOMAINS_07.index(d) for d in HARM_DOMAINS]
    drv_perm = [DRIVERS_07.index(d) for d in RISK_DRIVERS]
    nmh_idx = HARM_DOMAINS.index("No Material Harm")

    train_ex = t5.load_dataset_with_manifest("train")
    dev_ex = t5.load_dataset_with_manifest("dev")
    splits = t5.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, _ = t5.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]
    true_drv_tr = [e.risk_drivers for e in train_ex]

    # 1. Load exp05 prototype experts (CPU)
    fold_ckpts = torch.load(EXP_05_DIR / "models" / "proto_5fold_experts.pt", map_location="cpu", weights_only=False)
    exp04_bundle = joblib.load(t5.EXP_04_DIR / "models" / "experiment04_bundle.joblib")

    x_tr_5ch = pe5.encode_examples_to_5channels(train_ex, split_hint="train")
    oof_proto = np.zeros((len(train_ex), len(HARM_DOMAINS)), dtype=np.float32)
    for fold_idx, (_, val_idx) in enumerate(splits):
        xv = x_tr_5ch[val_idx]
        for ckpt in fold_ckpts[fold_idx]:
            col = pe5.DOMAIN2IDX[str(ckpt["domain_name"])]
            m = pe5.Stage08OptimizedDomainClassifier(
                initial_prototype_keys=ckpt["prototype_keys"],
                num_pos_prototypes=int(ckpt["num_pos"]),
                embed_dim=384, hidden_dim=384, num_channels=5, dropout=0.20,
            )
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            with torch.no_grad():
                p_val, _, _ = m(xv)
            oof_proto[val_idx, col] = p_val.numpy()
    dev_proto = pe5.predict_prototype_experts(dev_ex, fold_ckpts, split_hint="dev")

    # 2. Load cached exp03 ModernBERT + Tabular probabilities (exact IDs verified)
    c03 = np.load(EXP_07_DIR / "output_exp03_gnn" / "exp03_probs_cache.npz")
    oof_mb_dom, oof_tab_dom = c03["oof_mb_dom"], c03["oof_tab_dom"]
    dev_mb_dom, dev_tab_dom = c03["dev_mb_dom"], c03["dev_tab_dom"]
    oof_mb_drv, oof_tab_drv = c03["oof_mb_drv"], c03["oof_tab_drv"]
    dev_mb_drv, dev_tab_drv = c03["dev_mb_drv"], c03["dev_tab_drv"]
    oof_mb_sev, oof_tab_sev = c03["oof_mb_sev"], c03["oof_tab_sev"]
    dev_mb_sev, dev_tab_sev = c03["dev_mb_sev"], c03["dev_tab_sev"]

    # 3. Load exp07 Provenance R-GAT
    with np.load(EXP_07_DIR / "oof_gnn_probs.npz") as d:
        gnn07_os, gnn07_or = d["oof_sev"], d["oof_rsk"]
        gnn07_od = d["oof_dom"][:, dom_perm].copy()
        gnn07_odv = d["oof_drv"][:, drv_perm].copy()
    with np.load(EXP_07_DIR / "dev_gnn_probs.npz") as d:
        gnn07_ds, gnn07_dr = d["dev_sev"], d["dev_rsk"]
        gnn07_dd = d["dev_dom"][:, dom_perm].copy()
        gnn07_ddv = d["dev_drv"][:, drv_perm].copy()
    gnn07_od[:, nmh_idx] = 0.65 * gnn07_od[:, nmh_idx] + 0.35 * (1.0 - gnn07_or)
    gnn07_dd[:, nmh_idx] = 0.65 * gnn07_dd[:, nmh_idx] + 0.35 * (1.0 - gnn07_dr)

    # 4. Load exp09 Joint ModernBERT + Provenance R-GAT
    with np.load(EXP09_OUT / "oof_joint_probs.npz") as d:
        gnn09_os, gnn09_or = d["oof_sev"], d["oof_rsk"]
        gnn09_od = d["oof_dom"].copy()
        gnn09_odv = d["oof_drv"].copy()
    with np.load(EXP09_OUT / "dev_joint_probs.npz") as d:
        gnn09_ds, gnn09_dr = d["dev_sev"], d["dev_rsk"]
        gnn09_dd = d["dev_dom"].copy()
        gnn09_ddv = d["dev_drv"].copy()
    gnn09_od[:, nmh_idx] = 0.50 * gnn09_od[:, nmh_idx] + 0.50 * (1.0 - gnn09_or)
    gnn09_dd[:, nmh_idx] = 0.50 * gnn09_dd[:, nmh_idx] + 0.50 * (1.0 - gnn09_dr)

    # =========================================================================
    # TASK 2a: Select local stack on 568 OOF -> then combine with cached Groq
    # =========================================================================
    fallback_oof_4 = 0.35 * oof_proto + 0.30 * oof_mb_dom + 0.15 * oof_tab_dom + 0.20 * gnn07_od
    fallback_dev_4 = 0.35 * dev_proto + 0.30 * dev_mb_dom + 0.15 * dev_tab_dom + 0.20 * gnn07_dd
    oof_4src, dev_4src = _fit_per_domain_stack(
        [np.column_stack([_logit(oof_proto[:, c]), _logit(oof_mb_dom[:, c]), _logit(oof_tab_dom[:, c]), _logit(gnn07_od[:, c]), _logit(gnn07_or)]) for c in range(len(HARM_DOMAINS))],
        [np.column_stack([_logit(dev_proto[:, c]), _logit(dev_mb_dom[:, c]), _logit(dev_tab_dom[:, c]), _logit(gnn07_dd[:, c]), _logit(gnn07_dr)]) for c in range(len(HARM_DOMAINS))],
        fallback_oof_4, fallback_dev_4, Y_dom_tr, splits, c_reg=0.45,
    )

    fallback_oof_5 = 0.30 * oof_proto + 0.20 * oof_mb_dom + 0.15 * oof_tab_dom + 0.15 * gnn07_od + 0.20 * gnn09_od
    fallback_dev_5 = 0.30 * dev_proto + 0.20 * dev_mb_dom + 0.15 * dev_tab_dom + 0.15 * gnn07_dd + 0.20 * gnn09_dd
    best_c5, best_c5_nested = 0.35, -1.0
    oof_5src_best, dev_5src_best = oof_4src, dev_4src
    for c_reg in (0.20, 0.35, 0.45):
        o5, d5 = _fit_per_domain_stack(
            [np.column_stack([_logit(oof_proto[:, c]), _logit(oof_mb_dom[:, c]), _logit(oof_tab_dom[:, c]), _logit(gnn07_od[:, c]), _logit(gnn09_od[:, c]), _logit(0.5 * gnn07_or + 0.5 * gnn09_or)]) for c in range(len(HARM_DOMAINS))],
            [np.column_stack([_logit(dev_proto[:, c]), _logit(dev_mb_dom[:, c]), _logit(dev_tab_dom[:, c]), _logit(gnn07_dd[:, c]), _logit(gnn09_dd[:, c]), _logit(0.5 * gnn07_dr + 0.5 * gnn09_dr)]) for c in range(len(HARM_DOMAINS))],
            fallback_oof_5, fallback_dev_5, Y_dom_tr, splits, c_reg=c_reg,
        )
        sc = _nested_cv_score(o5, true_dom_tr, splits, HARM_DOMAINS, "No Material Harm", ExpectedJaccardDecoder)
        if sc > best_c5_nested:
            best_c5_nested, best_c5 = sc, c_reg
            oof_5src_best, dev_5src_best = o5, d5

    # Also test anchored probability blend between 4src and exp09
    best_a, best_blend_nested = 0.0, -1.0
    for a in (0.0, 0.10, 0.15, 0.20, 0.25):
        cand_o = (1.0 - a) * oof_4src + a * gnn09_od
        sc = _nested_cv_score(cand_o, true_dom_tr, splits, HARM_DOMAINS, "No Material Harm", ExpectedJaccardDecoder)
        if sc > best_blend_nested:
            best_blend_nested, best_a = sc, a
    oof_4p9 = (1.0 - best_a) * oof_4src + best_a * gnn09_od
    dev_4p9 = (1.0 - best_a) * dev_4src + best_a * gnn09_dd

    nested_4src = _nested_cv_score(oof_4src, true_dom_tr, splits, HARM_DOMAINS, "No Material Harm", ExpectedJaccardDecoder)
    print("\n[Task 2a Local Stack] Nested 5-Fold OOF Jaccard (N=568):")
    print(f"  stack_4src (exp05+07)        : {nested_4src:.4f}")
    print(f"  stack_5src (C={best_c5})         : {best_c5_nested:.4f}")
    print(f"  anchored_4src+exp09 (a={best_a:.2f}): {best_blend_nested:.4f}")

    cands_2a = {
        "stack_4src": (oof_4src, dev_4src, nested_4src),
        f"stack_5src(C={best_c5})": (oof_5src_best, dev_5src_best, best_c5_nested),
        f"anchored_4src+09({best_a:.2f})": (oof_4p9, dev_4p9, best_blend_nested),
    }
    win_2a_name = max(cands_2a, key=lambda k: cands_2a[k][2])
    oof_local_dom, dev_local_dom, _ = cands_2a[win_2a_name]
    print(f"  -> Selected local 2a stack: {win_2a_name}")
    dec_568_dom = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_local_dom, true_dom_tr)

    # Load cached Groq predictions on 40-row OOF calib and Dev
    retriever = t5._rag4.ScenarioSafeRAGRetriever(train_ex)
    calib_idx = t5._train4._select_stratified_calib_indices(train_ex, 40)
    calib_ex = [train_ex[i] for i in calib_idx]
    true_dom_cal = [e.risk_domains for e in calib_ex]
    true_drv_cal = [e.risk_drivers for e in calib_ex]
    y_sev_cal = y_sev_tr[calib_idx]

    groq_calib = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], calib_ex, retriever, k_shot=exp04_bundle["k_shot"])
    dev_groq = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], dev_ex, retriever, k_shot=exp04_bundle["k_shot"])

    best_wg, best_cal_j = (0.55, 0.35, 0.10), -1.0
    for ws in (0.45, 0.55, 0.60, 0.65):
        for wo in (0.20, 0.25, 0.30, 0.35, 0.40):
            wq = round(1.0 - ws - wo, 2)
            if wq < 0.05 or wq > 0.25:
                continue
            pc = ws * oof_local_dom[calib_idx] + wo * groq_calib["openai/gpt-oss-120b"]["domain_probs"] + wq * groq_calib["qwen/qwen3.8-27b"]["domain_probs"]
            j = _mean_jacc(true_dom_cal, dec_568_dom.predict(pc))
            if j > best_cal_j:
                best_cal_j, best_wg = j, (ws, wo, wq)
    dev_dom_final = best_wg[0] * dev_local_dom + best_wg[1] * dev_groq["openai/gpt-oss-120b"]["domain_probs"] + best_wg[2] * dev_groq["qwen/qwen3.8-27b"]["domain_probs"]
    pred_domains = dec_568_dom.predict(dev_dom_final)

    # =========================================================================
    # TASK 1: Local 568-row OOF Ridge (MB, Tab, exp07, exp09, rsk07, rsk09) + Groq
    # =========================================================================
    X_sev_oof = np.column_stack([oof_mb_sev, oof_tab_sev, gnn07_os, gnn09_os, gnn07_or, gnn09_or])
    X_sev_dev = np.column_stack([dev_mb_sev, dev_tab_sev, gnn07_ds, gnn09_ds, gnn07_dr, gnn09_dr])
    oof_ridge_s = np.zeros_like(oof_mb_sev)
    dev_ridge_s_folds = np.zeros((5, len(dev_ex)), dtype=np.float32)
    for f, (ti, vi) in enumerate(splits):
        reg = Ridge(alpha=15.0).fit(X_sev_oof[ti], y_sev_tr[ti])
        oof_ridge_s[vi] = reg.predict(X_sev_oof[vi])
        dev_ridge_s_folds[f] = reg.predict(X_sev_dev)
    dev_ridge_s = dev_ridge_s_folds.mean(axis=0).astype(np.float32)
    cal_568_sev = OrdinalSeverityCalibrator().fit(oof_ridge_s, y_sev_tr)

    blended_cal4 = t5._train4.combine_sources(
        {"modernbert": {"severity_cont": oof_mb_sev[calib_idx], "driver_probs": oof_mb_drv[calib_idx], "domain_probs": oof_mb_dom[calib_idx]},
         "tabular": {"severity_cont": oof_tab_sev[calib_idx], "driver_probs": oof_tab_drv[calib_idx], "domain_probs": oof_tab_dom[calib_idx]},
         **groq_calib},
        exp04_bundle["weights"],
    )
    blended_dv4 = t5._train4.combine_sources(
        {"modernbert": {"severity_cont": dev_mb_sev, "driver_probs": dev_mb_drv, "domain_probs": dev_mb_dom},
         "tabular": {"severity_cont": dev_tab_sev, "driver_probs": dev_tab_drv, "domain_probs": dev_tab_dom},
         **dev_groq},
        exp04_bundle["weights"],
    )

    groq_cal_sev = 0.65 * groq_calib["openai/gpt-oss-120b"]["severity_cont"] + 0.35 * groq_calib["qwen/qwen3.8-27b"]["severity_cont"]
    groq_dv_sev = 0.65 * dev_groq["openai/gpt-oss-120b"]["severity_cont"] + 0.35 * dev_groq["qwen/qwen3.8-27b"]["severity_cont"]

    best_s_cfg, best_s_cal_mae = ("ridge568_plus_groq", 0.0), 9e9
    for wg in (0.0, 0.15, 0.25, 0.35, 0.45):
        m = _mean_mae(y_sev_cal, cal_568_sev.predict((1.0 - wg) * oof_ridge_s[calib_idx] + wg * groq_cal_sev))
        if m < best_s_cal_mae:
            best_s_cal_mae, best_s_cfg = m, ("ridge568_plus_groq", wg)
    for w9 in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        m = _mean_mae(y_sev_cal, exp04_bundle["sev_cal"].predict((1.0 - w9) * blended_cal4["severity_cont"] + w9 * gnn09_os[calib_idx]))
        if m < best_s_cal_mae:
            best_s_cal_mae, best_s_cfg = m, ("exp04_plus_exp09", w9)

    print(f"\n[Task 1 Severity] OOF Ridge(568) calibrated MAE={_mean_mae(y_sev_tr, cal_568_sev.predict(oof_ridge_s)):.4f} | 40-row Calib Winner={best_s_cfg} (MAE={best_s_cal_mae:.4f})")
    if best_s_cfg[0] == "ridge568_plus_groq":
        wg = best_s_cfg[1]
        pred_severity = cal_568_sev.predict((1.0 - wg) * dev_ridge_s + wg * groq_dv_sev)
    else:
        w9 = best_s_cfg[1]
        pred_severity = exp04_bundle["sev_cal"].predict((1.0 - w9) * blended_dv4["severity_cont"] + w9 * gnn09_ds)

    # =========================================================================
    # TASK 2b: Local 568-row OOF Drivers [MB, Tab, exp07, exp09] + Groq on calib
    # =========================================================================
    oof_b03_drv = 0.55 * oof_mb_drv + 0.45 * oof_tab_drv
    dev_b03_drv = 0.55 * dev_mb_drv + 0.45 * dev_tab_drv
    best_d_local, best_d_nested = (0.10, 0.15), -1.0
    for w7 in (0.0, 0.10, 0.15, 0.20):
        for w9 in (0.0, 0.10, 0.15, 0.20, 0.25):
            if w7 + w9 > 0.45:
                continue
            cand_d = (1.0 - w7 - w9) * oof_b03_drv + w7 * gnn07_odv + w9 * gnn09_odv
            sc = _nested_cv_score(cand_d, true_drv_tr, splits, RISK_DRIVERS, "No Material Risk", ExpectedJaccardDecoder)
            if sc > best_d_nested:
                best_d_nested, best_d_local = sc, (w7, w9)
    w7_d, w9_d = best_d_local
    oof_local_drv = (1.0 - w7_d - w9_d) * oof_b03_drv + w7_d * gnn07_odv + w9_d * gnn09_odv
    dev_local_drv = (1.0 - w7_d - w9_d) * dev_b03_drv + w7_d * gnn07_ddv + w9_d * gnn09_ddv
    dec_568_drv = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(oof_local_drv, true_drv_tr)

    groq_cal_drv = 0.60 * groq_calib["openai/gpt-oss-120b"]["driver_probs"] + 0.40 * groq_calib["qwen/qwen3.8-27b"]["driver_probs"]
    groq_dv_drv = 0.60 * dev_groq["openai/gpt-oss-120b"]["driver_probs"] + 0.40 * dev_groq["qwen/qwen3.8-27b"]["driver_probs"]
    best_wd_g, best_drv_cal_j = 0.30, -1.0
    for wg in (0.15, 0.25, 0.30, 0.35, 0.45):
        j = _mean_jacc(true_drv_cal, dec_568_drv.predict((1.0 - wg) * oof_local_drv[calib_idx] + wg * groq_cal_drv))
        if j > best_drv_cal_j:
            best_drv_cal_j, best_wd_g = j, wg
    pred_drivers = dec_568_drv.predict((1.0 - best_wd_g) * dev_local_drv + best_wd_g * groq_dv_drv)
    print(f"[Task 2b Drivers] Local (w7={w7_d}, w9={w9_d}) Nested OOF={best_d_nested:.4f} | w_groq={best_wd_g:.2f} (calib J2b={best_drv_cal_j:.4f})")

    print("\n" + "=" * 82)
    print("FUSION BENCHMARK: EXPERIMENT 05 + EXPERIMENT 07 + EXPERIMENT 09")
    print("=" * 82)
    _report_with_buckets("OOF Local 5-fold (N=568)", train_ex, cal_568_sev.predict(oof_ridge_s), dec_568_dom.predict(oof_local_dom), dec_568_drv.predict(oof_local_drv))
    dev_stats = _report_with_buckets("DEV exp05+exp07+exp09", dev_ex, pred_severity, pred_domains, pred_drivers)

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import validate_value

    rows = []
    for i, ex in enumerate(dev_ex):
        sev, doms, drvs = int(pred_severity[i]), list(pred_domains[i]), list(pred_drivers[i])
        validate_value(sev, "1", ex.example_id)
        validate_value(doms, "2a", ex.example_id)
        validate_value(drvs, "2b", ex.example_id)
        rows.append({"example_id": ex.example_id, "risk_severity": sev, "risk_domains": doms, "risk_drivers": drvs})

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (args.out_dir / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
    with zipfile.ZipFile(args.out_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))

    (args.out_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "task2a": {"local_winner": win_2a_name, "groq_weights": best_wg, "nested_local": round(cands_2a[win_2a_name][2], 6)},
                "task1": {"winner": best_s_cfg, "calib_mae": round(best_s_cal_mae, 6)},
                "task2b": {"local_weights_w7_w9": best_d_local, "w_groq": best_wd_g, "nested_local": round(best_d_nested, 6)},
                "dev_stats": dev_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved validated archive -> {args.out_dir / 'submission.zip'}")

    if args.update_main_submission:
        SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
        (SUBMISSION_DIR / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
        with zipfile.ZipFile(SUBMISSION_DIR / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.jsonl", payload.encode("utf-8"))
        print(f"Updated main submission -> {SUBMISSION_DIR / 'submission.zip'}")


if __name__ == "__main__":
    main()
