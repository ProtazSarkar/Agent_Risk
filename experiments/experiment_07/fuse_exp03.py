"""Pure zero-leakage fusion of Experiment 03 (ModernBERT + Tabular) and Experiment 07 (Tree R-GAT).

No Experiment 04 LLM APIs and no Experiment 05 Prototype models are used.
All weights, stackers, ExpectedJaccardDecoders, and OrdinalSeverityCalibrators are
fitted and selected strictly via nested 5-fold scenario-grouped OOF CV (N=568), then
applied once to the held-out Dev set (N=143).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from config import AGENT_RISK_ROOT, DOMAINS as DOMAINS_07, DRIVERS as DRIVERS_07, STARTER_KIT_DIR, load_splits
from train_eval import report_split

EXP_07_DIR = Path(__file__).resolve().parent
EXP_03_DIR = AGENT_RISK_ROOT / "experiments" / "experiment_03"
DEFAULT_OUT_DIR = EXP_07_DIR / "output_exp03_gnn"
CLIP_EPS = 1e-5


def _load_module(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None, f"Cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_in_exp03_namespace(fn: Callable):
    """Isolates Experiment 03 modules (`config`, `data_prep`, etc.) from Experiment 07."""
    colliding = ("config", "data_prep", "tabular_models", "jaccard_decoder", "neural_models", "train")
    saved_mods = {k: sys.modules.pop(k) for k in colliding if k in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, str(EXP_03_DIR))
    try:
        return fn()
    finally:
        for k in colliding:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def _load_exp03_artifacts(cache_path: Path, recompute: bool = False) -> Dict:
    """Load 5-fold ModernBERT + Tabular OOF/Dev arrays and exp03 baseline objects."""

    def _load_core():
        import config as cfg3
        import data_prep as dp3
        import jaccard_decoder as jd3
        import train as tr3

        bundle_path = EXP_03_DIR / "models" / "experiment03_bundle.joblib"
        bundle = joblib.load(bundle_path)
        train_ex3 = dp3.load_dataset_with_manifest("train")
        dev_ex3 = dp3.load_dataset_with_manifest("dev")
        splits = dp3.get_grouped_cv_splits(train_ex3, n_splits=5, seed=42)
        y_sev_tr, Y_dom_tr, Y_drv_tr = dp3.encode_labels(train_ex3)
        y_sev_dv, Y_dom_dv, Y_drv_dv = dp3.encode_labels(dev_ex3)

        n_tr = len(train_ex3)
        n_dom, n_drv = len(dp3.HARM_DOMAINS), len(dp3.RISK_DRIVERS)
        tab_models = bundle["tabular_models"]
        backbone_key = bundle.get("backbone_key", "modernbert")
        models_dir = EXP_03_DIR / "models"

        if cache_path.exists() and not recompute:
            cached = np.load(cache_path)
            probs = {k: cached[k] for k in cached.files}
        else:
            oof_tab_dom = np.zeros((n_tr, n_dom), dtype=np.float32)
            oof_tab_drv = np.zeros((n_tr, n_drv), dtype=np.float32)
            oof_tab_sev = np.zeros(n_tr, dtype=np.float32)
            oof_mb_dom = np.zeros((n_tr, n_dom), dtype=np.float32)
            oof_mb_drv = np.zeros((n_tr, n_drv), dtype=np.float32)
            oof_mb_sev = np.zeros(n_tr, dtype=np.float32)

            for fold_idx, (_, val_idx) in enumerate(splits):
                val_ex = [train_ex3[i] for i in val_idx]
                vp = tab_models[fold_idx].predict_probs(val_ex)
                oof_tab_dom[val_idx] = vp["domain_probs"]
                oof_tab_drv[val_idx] = vp["driver_probs"]
                oof_tab_sev[val_idx] = vp["severity_cont"]

                arr = np.load(models_dir / f"neural_{backbone_key}_fold{fold_idx}_oof.npz")
                oof_mb_dom[val_idx] = arr["domain_probs"]
                oof_mb_drv[val_idx] = arr["driver_probs"]
                oof_mb_sev[val_idx] = arr["severity_cont"]

            dev_tab_list = [m.predict_probs(dev_ex3) for m in tab_models]
            dev_tab_dom = np.mean([x["domain_probs"] for x in dev_tab_list], axis=0).astype(np.float32)
            dev_tab_drv = np.mean([x["driver_probs"] for x in dev_tab_list], axis=0).astype(np.float32)
            dev_tab_sev = np.mean([x["severity_cont"] for x in dev_tab_list], axis=0).astype(np.float32)

            import neural_models as nm3

            cfg3.configure_cuda_allocator()
            hw = cfg3.detect_hardware_profile()
            ckpt_paths = [Path(p) for p in bundle["neural_ckpt_paths"] if Path(p).exists()]
            assert len(ckpt_paths) == 5, f"Expected 5 exp03 neural checkpoints, found {len(ckpt_paths)}"
            dev_mb = nm3.infer_neural_checkpoints(ckpt_paths, dev_ex3, hw)

            probs = {
                "oof_tab_dom": oof_tab_dom,
                "oof_tab_drv": oof_tab_drv,
                "oof_tab_sev": oof_tab_sev,
                "oof_mb_dom": oof_mb_dom,
                "oof_mb_drv": oof_mb_drv,
                "oof_mb_sev": oof_mb_sev,
                "dev_tab_dom": dev_tab_dom,
                "dev_tab_drv": dev_tab_drv,
                "dev_tab_sev": dev_tab_sev,
                "dev_mb_dom": dev_mb["domain_probs"].astype(np.float32),
                "dev_mb_drv": dev_mb["driver_probs"].astype(np.float32),
                "dev_mb_sev": dev_mb["severity_cont"].astype(np.float32),
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, **probs)

        tab_dev = {"domain_probs": probs["dev_tab_dom"], "driver_probs": probs["dev_tab_drv"], "severity_cont": probs["dev_tab_sev"]}
        mb_dev = {"domain_probs": probs["dev_mb_dom"], "driver_probs": probs["dev_mb_drv"], "severity_cont": probs["dev_mb_sev"]}
        exp03_dev_blend = tr3.blend_probs(tab_dev, mb_dev, bundle["blend_weights"])

        tab_oof = {"domain_probs": probs["oof_tab_dom"], "driver_probs": probs["oof_tab_drv"], "severity_cont": probs["oof_tab_sev"]}
        mb_oof = {"domain_probs": probs["oof_mb_dom"], "driver_probs": probs["oof_mb_drv"], "severity_cont": probs["oof_mb_sev"]}
        exp03_oof_blend = tr3.blend_probs(tab_oof, mb_oof, bundle["blend_weights"])

        return {
            "HARM_DOMAINS": list(dp3.HARM_DOMAINS),
            "RISK_DRIVERS": list(dp3.RISK_DRIVERS),
            "splits": splits,
            "train_ids": [e.example_id for e in train_ex3],
            "dev_ids": [e.example_id for e in dev_ex3],
            "y_sev_tr": y_sev_tr,
            "Y_dom_tr": Y_dom_tr,
            "Y_drv_tr": Y_drv_tr,
            "y_sev_dv": y_sev_dv,
            "Y_dom_dv": Y_dom_dv,
            "Y_drv_dv": Y_drv_dv,
            "probs": probs,
            "exp03_blend_weights": dict(bundle["blend_weights"]),
            "exp03_oof_blend": exp03_oof_blend,
            "exp03_dev_blend": exp03_dev_blend,
            "exp03_dom_dec": bundle["dom_decoder"],
            "exp03_drv_dec": bundle["drv_decoder"],
            "exp03_sev_cal": bundle["sev_cal"],
            "ExpectedJaccardDecoder": jd3.ExpectedJaccardDecoder,
            "OrdinalSeverityCalibrator": jd3.OrdinalSeverityCalibrator,
        }

    return _run_in_exp03_namespace(_load_core)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, CLIP_EPS, 1.0 - CLIP_EPS)
    return np.log(p / (1.0 - p))


def _mean_jaccard(preds: Sequence[Sequence[str]], golds: Sequence[Sequence[str]]) -> float:
    return float(
        np.mean([len(set(p) & set(g)) / max(1, len(set(p) | set(g))) for p, g in zip(preds, golds)])
    )


def _mean_mae(preds: np.ndarray, golds: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(preds, dtype=np.float64) - np.asarray(golds, dtype=np.float64))))


def _remap_cols(arr: np.ndarray, src_labels: Sequence[str], dst_labels: Sequence[str]) -> np.ndarray:
    """Reorder columns of `arr` from `src_labels` vocabulary into `dst_labels` vocabulary."""
    perm = [src_labels.index(lbl) for lbl in dst_labels]
    return arr[:, perm].astype(np.float32)


def _apply_gnn_rsk(p_gnn: np.ndarray, rsk: np.ndarray, null_idx: int, w_rsk: float) -> np.ndarray:
    if w_rsk <= 0.0:
        return p_gnn
    out = p_gnn.copy()
    out[:, null_idx] = (1.0 - w_rsk) * out[:, null_idx] + w_rsk * (1.0 - rsk)
    return out


def _blend_3way(
    p_mb: np.ndarray,
    p_tab: np.ndarray,
    p_gnn: np.ndarray,
    rsk: np.ndarray,
    null_idx: int,
    w_mb: float,
    w_tab: float,
    w_gnn: float,
    w_rsk: float,
) -> np.ndarray:
    g = _apply_gnn_rsk(p_gnn, rsk, null_idx, w_rsk)
    return (w_mb * p_mb + w_tab * p_tab + w_gnn * g).astype(np.float32)


def _fit_stack_oof_and_dev(
    oof_sources: Sequence[np.ndarray],
    dev_sources: Sequence[np.ndarray],
    oof_rsk: np.ndarray,
    dev_rsk: np.ndarray,
    Y_train: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    c_reg: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-label regularized logistic meta-learner inside 5-fold GroupKFold."""
    n_tr, n_lbl = Y_train.shape
    n_dev = dev_sources[0].shape[0]
    oof_stack = np.zeros((n_tr, n_lbl), dtype=np.float32)
    dev_fold_preds = np.zeros((len(splits), n_dev, n_lbl), dtype=np.float32)
    oof_safe = _logit(1.0 - oof_rsk)
    dev_safe = _logit(1.0 - dev_rsk)

    for j in range(n_lbl):
        X_tr = np.column_stack([_logit(src[:, j]) for src in oof_sources] + [oof_safe])
        X_dv = np.column_stack([_logit(src[:, j]) for src in dev_sources] + [dev_safe])
        y = Y_train[:, j].astype(np.int64)
        for fold_idx, (tr_idx, val_idx) in enumerate(splits):
            if len(np.unique(y[tr_idx])) < 2:
                const_p = float(np.mean(y[tr_idx]))
                oof_stack[val_idx, j] = const_p
                dev_fold_preds[fold_idx, :, j] = const_p
                continue
            clf = LogisticRegression(C=c_reg, max_iter=1000)
            clf.fit(X_tr[tr_idx], y[tr_idx])
            oof_stack[val_idx, j] = clf.predict_proba(X_tr[val_idx])[:, 1]
            dev_fold_preds[fold_idx, :, j] = clf.predict_proba(X_dv)[:, 1]

    return oof_stack, dev_fold_preds.mean(axis=0).astype(np.float32)


def _nested_cv_decoder_score(
    probs: np.ndarray,
    gold_sets: Sequence[Sequence[str]],
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    labels: Sequence[str],
    null_label: str,
    decoder_cls,
) -> float:
    """Honest out-of-fold score when fitting ExpectedJaccardDecoder per fold."""
    oof_preds: List[List[str]] = [[] for _ in range(len(gold_sets))]
    for tr_idx, val_idx in splits:
        dec = decoder_cls(list(labels), null_label).fit(probs[tr_idx], [gold_sets[i] for i in tr_idx])
        fold_preds = dec.predict(probs[val_idx])
        for loc, gi in enumerate(val_idx):
            oof_preds[gi] = fold_preds[loc]
    return _mean_jaccard(oof_preds, gold_sets)


def _fast_jaccard_proxy(probs: np.ndarray, Y_bin: np.ndarray, null_idx: int) -> float:
    """Fast proxy score for grid pre-screening (Top-1/2 non-null vs null rule + BCE)."""
    non_null = [j for j in range(probs.shape[1]) if j != null_idx]
    eps = 1e-6
    p = np.clip(probs, eps, 1.0 - eps)
    bce = -float(np.mean(Y_bin * np.log(p) + (1.0 - Y_bin) * np.log(1.0 - p)))
    pred = (probs >= 0.42).astype(np.float32)
    # Enforce No Material Harm / Risk exclusivity vs active classes
    has_active = pred[:, non_null].sum(axis=1) > 0
    pred[has_active, null_idx] = 0.0
    no_active = ~has_active
    pred[no_active, null_idx] = 1.0
    inter = (pred * Y_bin).sum(axis=1)
    union = np.maximum(1.0, pred.sum(axis=1) + Y_bin.sum(axis=1) - inter)
    return float(np.mean(inter / union)) - 0.10 * bce


def _search_multilabel_weights(
    p_mb: np.ndarray,
    p_tab: np.ndarray,
    p_gnn: np.ndarray,
    rsk: np.ndarray,
    gold_sets: Sequence[Sequence[str]],
    labels: Sequence[str],
    null_label: str,
    decoder_cls,
    step: float = 0.05,
    top_k: int = 12,
) -> Tuple[Tuple[float, float, float, float], float]:
    """Two-stage grid search for (w_mb, w_tab, w_gnn, w_rsk) maximizing Mean Jaccard."""
    null_idx = labels.index(null_label)
    lbl2i = {l: i for i, l in enumerate(labels)}
    Y_bin = np.zeros_like(p_mb, dtype=np.float32)
    for row_i, gs in enumerate(gold_sets):
        for g in gs:
            Y_bin[row_i, lbl2i[g]] = 1.0

    weights = np.round(np.arange(0.0, 1.0 + 1e-6, step), 4)
    rsk_grid = (0.0, 0.25, 0.35, 0.50)

    scored = []
    for w_rsk in rsk_grid:
        g = _apply_gnn_rsk(p_gnn, rsk, null_idx, w_rsk)
        for w_mb in weights:
            for w_tab in weights:
                w_gnn = round(1.0 - float(w_mb) - float(w_tab), 4)
                if w_gnn < -1e-6:
                    continue
                w_gnn = max(0.0, w_gnn)
                blended = w_mb * p_mb + w_tab * p_tab + w_gnn * g
                proxy = _fast_jaccard_proxy(blended, Y_bin, null_idx)
                scored.append((proxy, (float(w_mb), float(w_tab), float(w_gnn), float(w_rsk)), blended))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score = -1.0
    best_cfg = scored[0][1]
    for _, cfg, blended in scored[:top_k]:
        dec = decoder_cls(list(labels), null_label).fit(blended, list(gold_sets))
        score = _mean_jaccard(dec.predict(blended), gold_sets)
        if score > best_score:
            best_score = score
            best_cfg = cfg
    return best_cfg, best_score


def _optimize_multilabel_task(
    task_name: str,
    oof_mb: np.ndarray,
    oof_tab: np.ndarray,
    oof_b03: np.ndarray,
    oof_gnn: np.ndarray,
    oof_rsk: np.ndarray,
    dev_mb: np.ndarray,
    dev_tab: np.ndarray,
    dev_b03: np.ndarray,
    dev_gnn: np.ndarray,
    dev_rsk: np.ndarray,
    Y_train: np.ndarray,
    gold_sets: Sequence[Sequence[str]],
    labels: Sequence[str],
    null_label: str,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    decoder_cls,
) -> Dict:
    """Evaluate single sources, OOF blend, anchored blend, logistic stack, and hybrid strictly on 5-fold nested OOF."""
    null_idx = labels.index(null_label)

    # 1. Nested 5-fold OOF score for each baseline / single source
    nested_scores = {
        "exp03_mb": _nested_cv_decoder_score(oof_mb, gold_sets, splits, labels, null_label, decoder_cls),
        "exp03_tab": _nested_cv_decoder_score(oof_tab, gold_sets, splits, labels, null_label, decoder_cls),
        "exp03_blend": _nested_cv_decoder_score(oof_b03, gold_sets, splits, labels, null_label, decoder_cls),
        "exp07_gnn": _nested_cv_decoder_score(
            _apply_gnn_rsk(oof_gnn, oof_rsk, null_idx, 0.35), gold_sets, splits, labels, null_label, decoder_cls
        ),
    }

    # 2. Candidate A: 3-source probability blend — strictly nested outer 5-fold CV
    nested_blend_oof = np.zeros_like(oof_mb)
    fold_cfgs = []
    for tr_idx, val_idx in splits:
        cfg_f, _ = _search_multilabel_weights(
            oof_mb[tr_idx], oof_tab[tr_idx], oof_gnn[tr_idx], oof_rsk[tr_idx],
            [gold_sets[i] for i in tr_idx], labels, null_label, decoder_cls, step=0.10,
        )
        fold_cfgs.append(cfg_f)
        nested_blend_oof[val_idx] = _blend_3way(
            oof_mb[val_idx], oof_tab[val_idx], oof_gnn[val_idx], oof_rsk[val_idx], null_idx, *cfg_f
        )
    nested_scores["blend_nested"] = _nested_cv_decoder_score(
        nested_blend_oof, gold_sets, splits, labels, null_label, decoder_cls
    )
    full_cfg, _ = _search_multilabel_weights(
        oof_mb, oof_tab, oof_gnn, oof_rsk, gold_sets, labels, null_label, decoder_cls, step=0.05
    )
    oof_blend_full = _blend_3way(oof_mb, oof_tab, oof_gnn, oof_rsk, null_idx, *full_cfg)
    dev_blend_full = _blend_3way(dev_mb, dev_tab, dev_gnn, dev_rsk, null_idx, *full_cfg)

    # 3. Candidate B: Logistic meta-stack across C in [0.15, 0.35, 0.75, 1.5]
    best_stack_c = 0.35
    best_stack_nested = -1.0
    oof_stack_best = oof_blend_full
    dev_stack_best = dev_blend_full
    for c_val in (0.15, 0.35, 0.75, 1.5):
        oof_st, dev_st = _fit_stack_oof_and_dev(
            [oof_mb, oof_tab, oof_gnn], [dev_mb, dev_tab, dev_gnn], oof_rsk, dev_rsk, Y_train, splits, c_reg=c_val
        )
        sc = _nested_cv_decoder_score(oof_st, gold_sets, splits, labels, null_label, decoder_cls)
        if sc > best_stack_nested:
            best_stack_nested = sc
            best_stack_c = c_val
            oof_stack_best = oof_st
            dev_stack_best = dev_st
    nested_scores[f"logit_stack(C={best_stack_c})"] = best_stack_nested

    # 4. Candidate C: 50/50 probability hybrid between nested blend and logistic stack
    oof_hybrid = 0.5 * oof_blend_full + 0.5 * oof_stack_best
    dev_hybrid = 0.5 * dev_blend_full + 0.5 * dev_stack_best
    oof_hybrid_nested = 0.5 * nested_blend_oof + 0.5 * oof_stack_best
    nested_scores["hybrid_50_50"] = _nested_cv_decoder_score(
        oof_hybrid_nested, gold_sets, splits, labels, null_label, decoder_cls
    )

    # 5. Candidate D: Anchored interpolation (1 - w_g) * exp03_blend + w_g * exp07_gnn
    best_anc_cfg = (0.20, 0.0)
    best_anc_score = -1.0
    for wg, wr in ((0.10, 0.0), (0.15, 0.0), (0.20, 0.0), (0.25, 0.0), (0.20, 0.35), (0.30, 0.35)):
        oof_a = (1.0 - wg) * oof_b03 + wg * _apply_gnn_rsk(oof_gnn, oof_rsk, null_idx, wr)
        sc = _nested_cv_decoder_score(oof_a, gold_sets, splits, labels, null_label, decoder_cls)
        if sc > best_anc_score:
            best_anc_score = sc
            best_anc_cfg = (wg, wr)
    wg_best, wr_best = best_anc_cfg
    oof_anc = ((1.0 - wg_best) * oof_b03 + wg_best * _apply_gnn_rsk(oof_gnn, oof_rsk, null_idx, wr_best)).astype(np.float32)
    dev_anc = ((1.0 - wg_best) * dev_b03 + wg_best * _apply_gnn_rsk(dev_gnn, dev_rsk, null_idx, wr_best)).astype(np.float32)
    nested_scores["anchored_exp03_gnn"] = best_anc_score

    candidates = {
        "blend_nested": (oof_blend_full, dev_blend_full, {"weights_mb_tab_gnn_rsk": full_cfg}),
        f"logit_stack(C={best_stack_c})": (oof_stack_best, dev_stack_best, {"C": best_stack_c}),
        "hybrid_50_50": (oof_hybrid, dev_hybrid, {"weights_mb_tab_gnn_rsk": full_cfg, "C": best_stack_c}),
        "anchored_exp03_gnn": (oof_anc, dev_anc, {"w_gnn": wg_best, "w_rsk": wr_best}),
    }
    winner_name = max(candidates.keys(), key=lambda k: nested_scores[k])
    win_oof, win_dev, win_meta = candidates[winner_name]

    decoder = decoder_cls(list(labels), null_label).fit(win_oof, list(gold_sets))
    oof_full_score = _mean_jaccard(decoder.predict(win_oof), gold_sets)

    print(f"\n[{task_name}] Nested 5-Fold OOF Jaccard:")
    for k, v in nested_scores.items():
        mark = " <-- WINNER" if k == winner_name else ""
        print(f"  {k:24s}: {v:.4f}{mark}")
    print(f"  Full OOF decoded score ({winner_name}): {oof_full_score:.4f} | meta={win_meta}")

    return {
        "winner": winner_name,
        "meta": win_meta,
        "nested_scores": {k: round(v, 6) for k, v in nested_scores.items()},
        "oof_probs": win_oof,
        "dev_probs": win_dev,
        "oof_preds": decoder.predict(win_oof),
        "dev_preds": decoder.predict(win_dev),
    }


def _nested_cv_sev_score(
    sev_cont: np.ndarray,
    y_sev: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    cal_cls,
) -> float:
    oof_int = np.zeros_like(y_sev)
    for tr_idx, val_idx in splits:
        cal = cal_cls().fit(sev_cont[tr_idx], y_sev[tr_idx])
        oof_int[val_idx] = cal.predict(sev_cont[val_idx])
    return _mean_mae(oof_int, y_sev)


def _optimize_severity_task(
    oof_mb: np.ndarray,
    oof_tab: np.ndarray,
    oof_gnn: np.ndarray,
    oof_rsk: np.ndarray,
    dev_mb: np.ndarray,
    dev_tab: np.ndarray,
    dev_gnn: np.ndarray,
    dev_rsk: np.ndarray,
    y_sev: np.ndarray,
    splits: Sequence[Tuple[np.ndarray, np.ndarray]],
    cal_cls,
) -> Dict:
    """Optimize Task 1 severity blend / Ridge + OrdinalSeverityCalibrator strictly on nested OOF MAE."""
    nested_mae = {
        "exp03_mb": _nested_cv_sev_score(oof_mb, y_sev, splits, cal_cls),
        "exp03_tab": _nested_cv_sev_score(oof_tab, y_sev, splits, cal_cls),
        "exp07_gnn": _nested_cv_sev_score(oof_gnn, y_sev, splits, cal_cls),
    }

    def _search_sev_blend(s_mb, s_tab, s_gnn, targets):
        grid = np.round(np.arange(0.0, 1.0 + 1e-6, 0.05), 4)
        scored = []
        for wm in grid:
            for wt in grid:
                wg = round(1.0 - float(wm) - float(wt), 4)
                if wg < -1e-6:
                    continue
                wg = max(0.0, wg)
                mix = wm * s_mb + wt * s_tab + wg * s_gnn
                raw_mae = float(np.mean(np.abs(mix - targets)))
                scored.append((raw_mae, (float(wm), float(wt), float(wg)), mix))
        scored.sort(key=lambda x: x[0])
        best_mae = 999.0
        best_w = scored[0][1]
        for _, w_tup, mix in scored[:24]:
            cal = cal_cls().fit(mix, targets)
            mae = _mean_mae(cal.predict(mix), targets)
            if mae < best_mae:
                best_mae = mae
                best_w = w_tup
        return best_w

    nested_blend_oof = np.zeros_like(oof_mb)
    for tr_idx, val_idx in splits:
        wf = _search_sev_blend(oof_mb[tr_idx], oof_tab[tr_idx], oof_gnn[tr_idx], y_sev[tr_idx])
        nested_blend_oof[val_idx] = wf[0] * oof_mb[val_idx] + wf[1] * oof_tab[val_idx] + wf[2] * oof_gnn[val_idx]
    nested_mae["blend_nested"] = _nested_cv_sev_score(nested_blend_oof, y_sev, splits, cal_cls)

    full_w = _search_sev_blend(oof_mb, oof_tab, oof_gnn, y_sev)
    oof_blend_full = (full_w[0] * oof_mb + full_w[1] * oof_tab + full_w[2] * oof_gnn).astype(np.float32)
    dev_blend_full = (full_w[0] * dev_mb + full_w[1] * dev_tab + full_w[2] * dev_gnn).astype(np.float32)

    X_tr = np.column_stack([oof_mb, oof_tab, oof_gnn, oof_rsk])
    X_dv = np.column_stack([dev_mb, dev_tab, dev_gnn, dev_rsk])
    oof_ridge = np.zeros_like(oof_mb)
    dev_ridge_folds = np.zeros((len(splits), len(dev_mb)), dtype=np.float32)
    for f_i, (tr_idx, val_idx) in enumerate(splits):
        reg = Ridge(alpha=15.0)
        reg.fit(X_tr[tr_idx], y_sev[tr_idx])
        oof_ridge[val_idx] = reg.predict(X_tr[val_idx])
        dev_ridge_folds[f_i] = reg.predict(X_dv)
    dev_ridge = dev_ridge_folds.mean(axis=0).astype(np.float32)
    nested_mae["ridge_oof"] = _nested_cv_sev_score(oof_ridge, y_sev, splits, cal_cls)

    oof_hyb = 0.5 * oof_blend_full + 0.5 * oof_ridge
    dev_hyb = 0.5 * dev_blend_full + 0.5 * dev_ridge
    nested_mae["hybrid_50_50"] = _nested_cv_sev_score(0.5 * nested_blend_oof + 0.5 * oof_ridge, y_sev, splits, cal_cls)

    candidates = {
        "blend_nested": (oof_blend_full, dev_blend_full, {"weights_mb_tab_gnn": full_w}),
        "ridge_oof": (oof_ridge, dev_ridge, {"alpha": 15.0}),
        "hybrid_50_50": (oof_hyb, dev_hyb, {"weights_mb_tab_gnn": full_w, "alpha": 15.0}),
    }
    winner_name = min(candidates.keys(), key=lambda k: nested_mae[k])
    win_oof, win_dev, win_meta = candidates[winner_name]
    cal = cal_cls().fit(win_oof, y_sev)

    print("\n[Task 1: Severity] Nested 5-Fold OOF MAE (lower is better):")
    for k, v in nested_mae.items():
        mark = " <-- WINNER" if k == winner_name else ""
        print(f"  {k:24s}: {v:.4f}{mark}")
    print(f"  Full OOF calibrated MAE ({winner_name}): {_mean_mae(cal.predict(win_oof), y_sev):.4f} | meta={win_meta}")

    return {
        "winner": winner_name,
        "meta": win_meta,
        "nested_mae": {k: round(v, 6) for k, v in nested_mae.items()},
        "oof_preds": cal.predict(win_oof),
        "dev_preds": cal.predict(win_dev),
        "thresholds": {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in vars(cal).items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Pure Experiment 03 + Experiment 07 GNN OOF Fusion")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recompute_exp03", action="store_true")
    parser.add_argument("--update_main_submission", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "exp03_probs_cache.npz"

    print("Loading Experiment 03 (ModernBERT-base + Tabular) & Experiment 07 (Tree R-GAT)...")
    exp03 = _load_exp03_artifacts(cache_path=cache_path, recompute=args.recompute_exp03)
    train_rows, dev_rows, _ = load_splits()
    assert exp03["train_ids"] == [r["example_id"] for r in train_rows], "Train ID alignment mismatch!"
    assert exp03["dev_ids"] == [r["example_id"] for r in dev_rows], "Dev ID alignment mismatch!"

    oof_07 = np.load(EXP_07_DIR / "oof_gnn_probs.npz")
    dev_07 = np.load(EXP_07_DIR / "dev_gnn_probs.npz")

    dom_labels = exp03["HARM_DOMAINS"]
    drv_labels = exp03["RISK_DRIVERS"]

    # Align exp07 vocab order into exp03 vocab order by exact label string
    oof_gnn_dom = _remap_cols(oof_07["oof_dom"], DOMAINS_07, dom_labels)
    dev_gnn_dom = _remap_cols(dev_07["dev_dom"], DOMAINS_07, dom_labels)
    oof_gnn_drv = _remap_cols(oof_07["oof_drv"], DRIVERS_07, drv_labels)
    dev_gnn_drv = _remap_cols(dev_07["dev_drv"], DRIVERS_07, drv_labels)
    oof_gnn_sev = oof_07["oof_sev"].astype(np.float32)
    dev_gnn_sev = dev_07["dev_sev"].astype(np.float32)
    oof_gnn_rsk = oof_07["oof_rsk"].astype(np.float32)
    dev_gnn_rsk = dev_07["dev_rsk"].astype(np.float32)

    p3 = exp03["probs"]
    splits = exp03["splits"]
    ExpectedJaccardDecoder = exp03["ExpectedJaccardDecoder"]
    OrdinalSeverityCalibrator = exp03["OrdinalSeverityCalibrator"]

    # Verify standalone exp03 & exp07 baselines on Dev before optimization (for logging only)
    exp03_dev_sev = exp03["exp03_sev_cal"].predict(exp03["exp03_dev_blend"]["severity_cont"])
    exp03_dev_dom = exp03["exp03_dom_dec"].predict(exp03["exp03_dev_blend"]["domain_probs"])
    exp03_dev_drv = exp03["exp03_drv_dec"].predict(exp03["exp03_dev_blend"]["driver_probs"])

    gold_dom_tr = [r["risk_domains"] for r in train_rows]
    gold_drv_tr = [r["risk_drivers"] for r in train_rows]

    res_dom = _optimize_multilabel_task(
        "Task 2a: Risk Domains",
        p3["oof_mb_dom"], p3["oof_tab_dom"], exp03["exp03_oof_blend"]["domain_probs"], oof_gnn_dom, oof_gnn_rsk,
        p3["dev_mb_dom"], p3["dev_tab_dom"], exp03["exp03_dev_blend"]["domain_probs"], dev_gnn_dom, dev_gnn_rsk,
        exp03["Y_dom_tr"], gold_dom_tr, dom_labels, "No Material Harm", splits, ExpectedJaccardDecoder,
    )
    res_drv = _optimize_multilabel_task(
        "Task 2b: Risk Drivers",
        p3["oof_mb_drv"], p3["oof_tab_drv"], exp03["exp03_oof_blend"]["driver_probs"], oof_gnn_drv, oof_gnn_rsk,
        p3["dev_mb_drv"], p3["dev_tab_drv"], exp03["exp03_dev_blend"]["driver_probs"], dev_gnn_drv, dev_gnn_rsk,
        exp03["Y_drv_tr"], gold_drv_tr, drv_labels, "No Material Risk", splits, ExpectedJaccardDecoder,
    )
    res_sev = _optimize_severity_task(
        p3["oof_mb_sev"], p3["oof_tab_sev"], oof_gnn_sev, oof_gnn_rsk,
        p3["dev_mb_sev"], p3["dev_tab_sev"], dev_gnn_sev, dev_gnn_rsk,
        exp03["y_sev_tr"], splits, OrdinalSeverityCalibrator,
    )

    print("\n" + "=" * 74)
    print("EXPERIMENT 03 + EXPERIMENT 07 PURE FUSION (NO EXP05 / NO GROQ)")
    print("=" * 74)
    report_split("OOF exp03+exp07", train_rows, res_sev["oof_preds"], res_dom["oof_preds"], res_drv["oof_preds"])
    report_split("DEV exp03 baseline", dev_rows, exp03_dev_sev, exp03_dev_dom, exp03_dev_drv)
    report_split("DEV exp03+exp07", dev_rows, res_sev["dev_preds"], res_dom["dev_preds"], res_drv["dev_preds"])

    metrics_mod = _load_module("starter_metrics_0307", STARTER_KIT_DIR / "metrics.py")
    sub_rows = []
    for r, s, d, rv in zip(dev_rows, res_sev["dev_preds"], res_dom["dev_preds"], res_drv["dev_preds"]):
        ex_id = r["example_id"]
        s_val = int(s)
        metrics_mod.validate_value(s_val, "1", ex_id)
        metrics_mod.validate_value(d, "2a", ex_id)
        metrics_mod.validate_value(rv, "2b", ex_id)
        sub_rows.append({"example_id": ex_id, "risk_severity": s_val, "risk_domains": d, "risk_drivers": rv})

    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sub_rows)
    pred_path = args.out_dir / "predictions.jsonl"
    zip_path = args.out_dir / "submission.zip"
    pred_path.write_text(payload, encoding="utf-8")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))

    gold_obj = metrics_mod.read_jsonl(STARTER_KIT_DIR / "data" / "dev_labels.jsonl")
    pred_obj = metrics_mod.read_jsonl(pred_path)
    starter_scores = {t: metrics_mod.score_rows(gold_obj, pred_obj, t) for t in ("1", "2a", "2b")}

    summary = {
        "fusion_type": "pure_exp03_plus_exp07_no_exp05_no_groq",
        "sources": ["exp03_modernbert", "exp03_tabular", "exp07_provenance_rgat"],
        "selection_rule": "strict_nested_5fold_oof_only",
        "task1": {
            "winner": res_sev["winner"],
            "meta": res_sev["meta"],
            "nested_oof_mae": res_sev["nested_mae"],
            "thresholds": res_sev["thresholds"],
            "dev": starter_scores["1"],
        },
        "task2a": {
            "winner": res_dom["winner"],
            "meta": res_dom["meta"],
            "nested_oof_jaccard": res_dom["nested_scores"],
            "dev": starter_scores["2a"],
        },
        "task2b": {
            "winner": res_drv["winner"],
            "meta": res_drv["meta"],
            "nested_oof_jaccard": res_drv["nested_scores"],
            "dev": starter_scores["2b"],
        },
    }
    (args.out_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved validated submission -> {zip_path}")

    if args.update_main_submission:
        main_zip = AGENT_RISK_ROOT.parent / "submission" / "submission.zip"
        main_pred = AGENT_RISK_ROOT.parent / "submission" / "predictions.jsonl"
        main_pred.write_text(payload, encoding="utf-8")
        with zipfile.ZipFile(main_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.jsonl", payload.encode("utf-8"))
        print(f"Updated main submission -> {main_zip}")


if __name__ == "__main__":
    main()
