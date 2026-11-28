"""
Experiment 04 Calibrator & Hybrid Stacker:
Combines 5-fold ModernBERT + MultiChannelTabularModel (from experiment_03) with
RAG Few-Shot Groq LLM models (gpt-oss-120b + qwen3.8-27b) via OOF weight search
and Expected-Jaccard optimal set decoding.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
from sklearn.metrics import cohen_kappa_score

from config import (
    DEFAULT_GROQ_MODELS,
    EXP_03_DIR,
    MODELS_DIR,
    OUTPUT_DIR,
)
from exp03_bridge import infer_exp03_on_examples, load_exp03_oof_arrays
from groq_predictor import predict_all_groq_models
from rag_retriever import (
    AgentRiskExample,
    HARM_DOMAINS,
    RISK_DRIVERS,
    ScenarioSafeRAGRetriever,
    compute_exact_accuracy,
    compute_mae,
    compute_mean_jaccard,
    compute_within1_accuracy,
    encode_labels,
    get_grouped_cv_splits,
    load_dataset_with_manifest,
)


def _load_mod(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_jacc_mod = _load_mod("exp03_jaccard_decoder", EXP_03_DIR / "jaccard_decoder.py")
ExpectedJaccardDecoder = _jacc_mod.ExpectedJaccardDecoder
OrdinalSeverityCalibrator = _jacc_mod.OrdinalSeverityCalibrator


def _select_stratified_calib_indices(train_examples: List[AgentRiskExample], calib_size: int, seed: int = 42) -> List[int]:
    if calib_size >= len(train_examples):
        return list(range(len(train_examples)))
    rng = np.random.default_rng(seed)
    by_sev: Dict[int, List[int]] = {s: [] for s in range(1, 6)}
    for i, ex in enumerate(train_examples):
        by_sev[ex.risk_severity].append(i)

    chosen: List[int] = []
    total = len(train_examples)
    for idxs in by_sev.values():
        n_take = max(1 if idxs else 0, round(calib_size * len(idxs) / total))
        perm = rng.permutation(idxs).tolist()
        chosen.extend(perm[:n_take])
    return sorted(chosen[:calib_size])


def _simplex_grid(n_models: int, step: float = 0.2) -> List[np.ndarray]:
    steps = int(round(1.0 / step))
    weights: List[np.ndarray] = []

    def rec(idx: int, rem: int, cur: List[int]):
        if idx == n_models - 1:
            weights.append(np.array(cur + [rem], dtype=np.float64) * step)
            return
        for k in range(rem + 1):
            rec(idx + 1, rem - k, cur + [k])

    rec(0, steps, [])
    return weights


def combine_sources(source_preds: Dict[str, Dict[str, np.ndarray]], weights: Dict[str, Dict[str, float]]) -> Dict[str, np.ndarray]:
    names = list(source_preds.keys())
    n = len(next(iter(source_preds.values()))["severity_cont"])
    dom = np.zeros((n, len(HARM_DOMAINS)), dtype=np.float32)
    drv = np.zeros((n, len(RISK_DRIVERS)), dtype=np.float32)
    sev = np.zeros(n, dtype=np.float32)
    for name in names:
        dom += weights["domain"][name] * source_preds[name]["domain_probs"]
        drv += weights["driver"][name] * source_preds[name]["driver_probs"]
        sev += weights["severity"][name] * source_preds[name]["severity_cont"]
    return {"domain_probs": dom, "driver_probs": drv, "severity_cont": sev}


def _optimize_source_weights(
    calib_sources: Dict[str, Dict[str, np.ndarray]],
    calib_examples: List[AgentRiskExample],
) -> Dict[str, Dict[str, float]]:
    names = list(calib_sources.keys())
    grid = _simplex_grid(len(names), step=0.1 if len(names) <= 4 else 0.2)
    y_sev, _, _ = encode_labels(calib_examples)
    true_dom = [ex.risk_domains for ex in calib_examples]
    true_drv = [ex.risk_drivers for ex in calib_examples]

    # Mild regularization toward balanced ensemble prevents 40-row calibration from dropping strong models
    uniform = np.ones(len(names), dtype=np.float64) / len(names)

    best_dom_w, best_j2a = None, -1.0
    for w_vec in grid:
        if (len(names) <= 4 and np.min(w_vec) < 0.099) or np.max(w_vec) > 0.61:
            continue
        blend = sum(w_vec[i] * calib_sources[names[i]]["domain_probs"] for i in range(len(names)))
        dec = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(blend, true_dom, min_support_for_bias=999)
        reg = 0.025 * float(np.sum((w_vec - uniform) ** 2))
        j = compute_mean_jaccard(true_dom, dec.predict(blend)) - reg
        if j > best_j2a:
            best_j2a = j
            best_dom_w = {names[i]: float(round(w_vec[i], 3)) for i in range(len(names))}

    best_drv_w, best_j2b = None, -1.0
    for w_vec in grid:
        if (len(names) <= 4 and np.min(w_vec) < 0.099) or np.max(w_vec) > 0.61:
            continue
        blend = sum(w_vec[i] * calib_sources[names[i]]["driver_probs"] for i in range(len(names)))
        dec = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(blend, true_drv, min_support_for_bias=999)
        reg = 0.025 * float(np.sum((w_vec - uniform) ** 2))
        j = compute_mean_jaccard(true_drv, dec.predict(blend)) - reg
        if j > best_j2b:
            best_j2b = j
            best_drv_w = {names[i]: float(round(w_vec[i], 3)) for i in range(len(names))}

    best_sev_w, best_mae = None, 999.0
    for w_vec in grid:
        if (len(names) <= 4 and np.min(w_vec) < 0.099) or np.max(w_vec) > 0.61:
            continue
        blend = sum(w_vec[i] * calib_sources[names[i]]["severity_cont"] for i in range(len(names)))
        cal = OrdinalSeverityCalibrator().fit(blend, y_sev)
        reg = 0.015 * float(np.sum((w_vec - uniform) ** 2))
        m = compute_mae(y_sev, cal.predict(blend)) + reg
        if m < best_mae:
            best_mae = m
            best_sev_w = {names[i]: float(round(w_vec[i], 3)) for i in range(len(names))}

    assert best_dom_w and best_drv_w and best_sev_w
    return {"domain": best_dom_w, "driver": best_drv_w, "severity": best_sev_w}


def main():
    parser = argparse.ArgumentParser(description="Experiment 04 RAG-Groq + ModernBERT Hybrid Calibrator")
    parser.add_argument("--groq_models", nargs="+", default=DEFAULT_GROQ_MODELS)
    parser.add_argument("--calib_size", type=int, default=45, help="Stratified OOF calibration examples from train.jsonl")
    parser.add_argument("--k_shot", type=int, default=3)
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_examples = load_dataset_with_manifest("train")
    splits = get_grouped_cv_splits(train_examples, n_splits=5, seed=42)
    oof_exp03 = load_exp03_oof_arrays(len(train_examples), splits, len(HARM_DOMAINS), len(RISK_DRIVERS))

    retriever = ScenarioSafeRAGRetriever(train_examples)
    calib_idx = _select_stratified_calib_indices(train_examples, args.calib_size)
    calib_examples = [train_examples[i] for i in calib_idx]

    print(f"=== Step 1: Calibrating on {len(calib_examples)} scenario-safe OOF examples ===")
    groq_calib = predict_all_groq_models(args.groq_models, calib_examples, retriever, k_shot=args.k_shot)

    calib_sources: Dict[str, Dict[str, np.ndarray]] = {
        "modernbert": {k: v[calib_idx] for k, v in oof_exp03["modernbert"].items()},
        "tabular": {k: v[calib_idx] for k, v in oof_exp03["tabular"].items()},
    }
    for m_id, m_preds in groq_calib.items():
        calib_sources[m_id] = m_preds

    weights = _optimize_source_weights(calib_sources, calib_examples)
    blended_calib = combine_sources(calib_sources, weights)

    y_sev_cal, _, _ = encode_labels(calib_examples)
    true_dom_cal = [ex.risk_domains for ex in calib_examples]
    true_drv_cal = [ex.risk_drivers for ex in calib_examples]

    # Avoid overfitting 11 per-class biases on a small calibration slice
    min_bias_sup = 8 if len(calib_examples) >= 150 else 999
    dom_decoder = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(
        blended_calib["domain_probs"], true_dom_cal, min_support_for_bias=min_bias_sup
    )
    drv_decoder = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(
        blended_calib["driver_probs"], true_drv_cal, min_support_for_bias=min_bias_sup
    )
    # Recompute co-occurrence PMI on all 568 training rows (richer pair statistics)
    dom_decoder.cooc_pmi = dom_decoder._compute_pmi([ex.risk_domains for ex in train_examples])
    drv_decoder.cooc_pmi = drv_decoder._compute_pmi([ex.risk_drivers for ex in train_examples])
    sev_cal = OrdinalSeverityCalibrator().fit(blended_calib["severity_cont"], y_sev_cal)

    calib_metrics = {
        "task1_mae": round(compute_mae(y_sev_cal, sev_cal.predict(blended_calib["severity_cont"])), 4),
        "task2a_jaccard": round(compute_mean_jaccard(true_dom_cal, dom_decoder.predict(blended_calib["domain_probs"])), 4),
        "task2b_jaccard": round(compute_mean_jaccard(true_drv_cal, drv_decoder.predict(blended_calib["driver_probs"])), 4),
    }
    print("Calibration OOF Metrics:", json.dumps(calib_metrics, indent=2))
    print("Learned Blend Weights:", json.dumps(weights, indent=2))

    print("\n=== Step 2: Evaluating Hybrid Ensemble on Held-Out Dev (N=143) ===")
    dev_examples = load_dataset_with_manifest("dev")
    dev_sources = infer_exp03_on_examples(dev_examples)
    groq_dev = predict_all_groq_models(args.groq_models, dev_examples, retriever, k_shot=args.k_shot)
    for m_id, m_preds in groq_dev.items():
        dev_sources[m_id] = m_preds

    y_sev_dev, _, _ = encode_labels(dev_examples)
    true_dom_dev = [ex.risk_domains for ex in dev_examples]
    true_drv_dev = [ex.risk_drivers for ex in dev_examples]
    per_source_dev = {}
    for s_name, s_pred in dev_sources.items():
        s_dom_dec = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(calib_sources[s_name]["domain_probs"], true_dom_cal)
        s_drv_dec = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(calib_sources[s_name]["driver_probs"], true_drv_cal)
        s_sev_cal = OrdinalSeverityCalibrator().fit(calib_sources[s_name]["severity_cont"], y_sev_cal)
        per_source_dev[s_name] = {
            "task1_mae": round(compute_mae(y_sev_dev, s_sev_cal.predict(s_pred["severity_cont"])), 4),
            "task2a_jaccard": round(compute_mean_jaccard(true_dom_dev, s_dom_dec.predict(s_pred["domain_probs"])), 4),
            "task2b_jaccard": round(compute_mean_jaccard(true_drv_dev, s_drv_dec.predict(s_pred["driver_probs"])), 4),
        }

    blended_dev = combine_sources(dev_sources, weights)
    pred_dom = dom_decoder.predict(blended_dev["domain_probs"])
    pred_drv = drv_decoder.predict(blended_dev["driver_probs"])
    pred_sev = sev_cal.predict(blended_dev["severity_cont"])

    dev_metrics = {
        "task1_mae": round(compute_mae(y_sev_dev, pred_sev), 4),
        "task1_exact_acc": round(compute_exact_accuracy(y_sev_dev, pred_sev), 4),
        "task1_within1_acc": round(compute_within1_accuracy(y_sev_dev, pred_sev), 4),
        "task1_qwk": round(float(cohen_kappa_score(y_sev_dev, pred_sev, weights="quadratic")), 4),
        "task2a_jaccard": round(compute_mean_jaccard(true_dom_dev, pred_dom), 4),
        "task2b_jaccard": round(compute_mean_jaccard(true_drv_dev, pred_drv), 4),
    }
    print("Per-Source Dev Metrics:", json.dumps(per_source_dev, indent=2))
    print("Hybrid Ensemble Dev Metrics:", json.dumps(dev_metrics, indent=2))

    bundle_path = MODELS_DIR / "experiment04_bundle.joblib"
    joblib.dump(
        {
            "groq_models": args.groq_models,
            "k_shot": args.k_shot,
            "weights": weights,
            "dom_decoder": dom_decoder,
            "drv_decoder": drv_decoder,
            "sev_cal": sev_cal,
        },
        bundle_path,
    )
    (OUTPUT_DIR / "benchmark_results.json").write_text(
        json.dumps(
            {
                "groq_models": args.groq_models,
                "calib_size": len(calib_examples),
                "weights": weights,
                "calib_metrics": calib_metrics,
                "per_source_dev": per_source_dev,
                "dev_metrics": dev_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Experiment 04 bundle -> {bundle_path}")


if __name__ == "__main__":
    main()
