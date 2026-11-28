"""
Experiment 05: Per-Domain Specialist Fusion & Expected-Jaccard Calibration.

Combines:
  1. Leak-free 5-fold 11-Domain Prototype Cross-Attention Experts (MiniLM 5-channel)
  2. 5-fold ModernBERT-base + MultiChannelTabularModel (from experiment_03)
  3. Cached RAG Few-Shot Groq LLMs (from experiment_04)
Learns per-domain specialist calibration on scenario-grouped OOF data, then optimizes
the global fusion with ExpectedJaccardDecoder.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import torch

from config import EXP_03_DIR, EXP_04_DIR, MODELS_DIR, OUTPUT_DIR
from prototype_experts import PerDomainCalibrator, encode_examples_to_5channels, predict_prototype_experts, train_5fold_prototype_experts


def _load_isolated(name: str, path: Path, base_dir: Path):
    if name in sys.modules:
        return sys.modules[name]
    colliding = ("config", "data_prep", "tabular_models", "jaccard_decoder", "neural_models", "rag_retriever", "groq_predictor", "exp03_bridge", "train")
    saved_mods = {k: sys.modules.pop(k) for k in colliding if k in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, str(base_dir))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k in colliding:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


_dp3 = _load_isolated("exp03_dp_05", EXP_03_DIR / "data_prep.py", EXP_03_DIR)
_jacc_mod = _load_isolated("exp03_jaccard_decoder", EXP_03_DIR / "jaccard_decoder.py", EXP_03_DIR)
_bridge4 = _load_isolated("exp04_bridge_05", EXP_04_DIR / "exp03_bridge.py", EXP_04_DIR)
_groq4 = _load_isolated("exp04_groq_05", EXP_04_DIR / "groq_predictor.py", EXP_04_DIR)
_rag4 = _load_isolated("exp04_rag_05", EXP_04_DIR / "rag_retriever.py", EXP_04_DIR)
_train4 = _load_isolated("exp04_train_05", EXP_04_DIR / "train.py", EXP_04_DIR)

HARM_DOMAINS = _dp3.HARM_DOMAINS
RISK_DRIVERS = _dp3.RISK_DRIVERS
encode_labels = _dp3.encode_labels
get_grouped_cv_splits = _dp3.get_grouped_cv_splits
load_dataset_with_manifest = _dp3.load_dataset_with_manifest
compute_mean_jaccard = _dp3.compute_mean_jaccard
compute_mae = _dp3.compute_mae
compute_exact_accuracy = _dp3.compute_exact_accuracy
compute_within1_accuracy = _dp3.compute_within1_accuracy

ExpectedJaccardDecoder = _jacc_mod.ExpectedJaccardDecoder
OrdinalSeverityCalibrator = _jacc_mod.OrdinalSeverityCalibrator


def main():
    parser = argparse.ArgumentParser(description="Experiment 05 Prototype Cross-Attention + Per-Domain Fusion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse_proto", action="store_true", help="Reuse cached models/proto_5fold_experts.pt")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_examples = load_dataset_with_manifest("train")
    y_sev, Y_dom, Y_drv = encode_labels(train_examples)
    splits = get_grouped_cv_splits(train_examples, n_splits=5, seed=args.seed)

    proto_ckpt_path = MODELS_DIR / "proto_5fold_experts.pt"
    if args.reuse_proto and proto_ckpt_path.exists():
        print("=== Step 1: Reusing Cached 5-Fold 11-Domain Prototype Experts ===")
        fold_ckpts = torch.load(proto_ckpt_path, map_location="cpu", weights_only=False)
        x_tr_5ch = encode_examples_to_5channels(train_examples, split_hint="train")
        oof_proto = np.zeros((len(train_examples), len(HARM_DOMAINS)), dtype=np.float32)
        for fold_idx, (_, val_idx) in enumerate(splits):
            val_ex = [train_examples[i] for i in val_idx]
            # Predict using fold_idx's prototype expert slice directly
            from prototype_experts import DOMAIN2IDX, Stage08OptimizedDomainClassifier
            dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            xv = x_tr_5ch[val_idx].to(dev_t)
            for ckpt in fold_ckpts[fold_idx]:
                col = DOMAIN2IDX[str(ckpt["domain_name"])]
                m = Stage08OptimizedDomainClassifier(
                    initial_prototype_keys=ckpt["prototype_keys"].to(dev_t),
                    num_pos_prototypes=int(ckpt["num_pos"]),
                    embed_dim=384, hidden_dim=384, num_channels=5, dropout=0.20,
                ).to(dev_t)
                m.load_state_dict({k: v.to(dev_t) for k, v in ckpt["state_dict"].items()})
                m.eval()
                with torch.no_grad():
                    p_val, _, _ = m(xv)
                oof_proto[val_idx, col] = p_val.cpu().numpy()
    else:
        print("=== Step 1: Training 5-Fold Leak-Free 11-Domain Prototype Experts ===")
        oof_proto, fold_ckpts = train_5fold_prototype_experts(train_examples, Y_dom, splits, seed=args.seed)

    print("=== Step 2: Loading 568-Row OOF (ModernBERT + Tabular) & Per-Domain Calibration ===")
    oof3 = _bridge4.load_exp03_oof_arrays(len(train_examples), splits, len(HARM_DOMAINS), len(RISK_DRIVERS))
    oof_mb = oof3["modernbert"]["domain_probs"]
    oof_tab = oof3["tabular"]["domain_probs"]

    # Evaluate standalone 5-fold prototype experts on full 568 OOF
    true_dom_all = [ex.risk_domains for ex in train_examples]
    dec_proto_only = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_proto, true_dom_all)
    oof_proto_jacc = compute_mean_jaccard(true_dom_all, dec_proto_only.predict(oof_proto))

    # Leak-free OOF of PerDomainCalibrator (fit inside each fold!)
    oof_specialist = np.zeros_like(oof_proto)
    for _, val_idx in splits:
        tr_idx = np.setdiff1d(np.arange(len(train_examples)), val_idx)
        cal = PerDomainCalibrator().fit(oof_proto[tr_idx], oof_mb[tr_idx], oof_tab[tr_idx], Y_dom[tr_idx])
        oof_specialist[val_idx] = cal.predict_proba(oof_proto[val_idx], oof_mb[val_idx], oof_tab[val_idx])

    dec_spec = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_specialist, true_dom_all)
    oof_spec_jacc = compute_mean_jaccard(true_dom_all, dec_spec.predict(oof_specialist))
    print(f"568-Row OOF 2a Jaccard -> Proto-Experts alone: {oof_proto_jacc:.4f} | Per-Domain Fusion (Proto+MB+Tab): {oof_spec_jacc:.4f}")

    # Refit PerDomainCalibrator on all 568 OOF rows
    final_spec_cal = PerDomainCalibrator().fit(oof_proto, oof_mb, oof_tab, Y_dom)

    print("\n=== Step 3: Integrating Cached Groq RAG-LLM Signals (Calibration + Dev) ===")
    exp04_bundle = joblib.load(EXP_04_DIR / "models" / "experiment04_bundle.joblib")
    calib_idx = _train4._select_stratified_calib_indices(train_examples, 40)
    calib_examples = [train_examples[i] for i in calib_idx]
    true_dom_cal = [ex.risk_domains for ex in calib_examples]

    retriever = _rag4.ScenarioSafeRAGRetriever(train_examples)
    groq_calib = _groq4.predict_all_groq_models(exp04_bundle["groq_models"], calib_examples, retriever, k_shot=exp04_bundle["k_shot"])

    # Optimize blend between Local Specialist (Proto+MB+Tab) and Groq LLMs on 40-row OOF
    g_oss_cal = groq_calib["openai/gpt-oss-120b"]["domain_probs"]
    g_qwen_cal = groq_calib["qwen/qwen3.8-27b"]["domain_probs"]
    spec_cal_probs = oof_specialist[calib_idx]

    best_w = (0.55, 0.35, 0.10)
    best_cal_j = -1.0
    for w_spec in [0.40, 0.50, 0.55, 0.60, 0.70]:
        for w_oss in [0.20, 0.25, 0.30, 0.35, 0.40]:
            w_qwen = round(1.0 - w_spec - w_oss, 2)
            if w_qwen < 0.05 or w_qwen > 0.30:
                continue
            p_cal = w_spec * spec_cal_probs + w_oss * g_oss_cal + w_qwen * g_qwen_cal
            dec = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(p_cal, true_dom_cal, min_support_for_bias=999)
            dec.cooc_pmi = dec._compute_pmi(true_dom_all)
            j = compute_mean_jaccard(true_dom_cal, dec.predict(p_cal))
            if j > best_cal_j:
                best_cal_j = j
                best_w = (w_spec, w_oss, w_qwen)

    p_cal_best = best_w[0] * spec_cal_probs + best_w[1] * g_oss_cal + best_w[2] * g_qwen_cal
    final_dom_decoder = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(p_cal_best, true_dom_cal, min_support_for_bias=999)
    final_dom_decoder.cooc_pmi = final_dom_decoder._compute_pmi(true_dom_all)
    print(f"Learned Exp05 2a Blend (LocalSpecialist={best_w[0]}, gpt-oss-120b={best_w[1]}, qwen3.8={best_w[2]}) -> Calib OOF={best_cal_j:.4f}")

    print("\n=== Step 4: Evaluating All Ablations on Held-Out Dev (N=143) ===")
    dev_examples = load_dataset_with_manifest("dev")
    true_dom_dev = [ex.risk_domains for ex in dev_examples]
    dev_proto = predict_prototype_experts(dev_examples, fold_ckpts, split_hint="dev")
    dev_exp03 = _bridge4.infer_exp03_on_examples(dev_examples)
    dev_groq = _groq4.predict_all_groq_models(exp04_bundle["groq_models"], dev_examples, retriever, k_shot=exp04_bundle["k_shot"])

    dev_spec = final_spec_cal.predict_proba(dev_proto, dev_exp03["modernbert"]["domain_probs"], dev_exp03["tabular"]["domain_probs"])
    dev_fused = best_w[0] * dev_spec + best_w[1] * dev_groq["openai/gpt-oss-120b"]["domain_probs"] + best_w[2] * dev_groq["qwen/qwen3.8-27b"]["domain_probs"]

    j_proto_only = compute_mean_jaccard(true_dom_dev, dec_proto_only.predict(dev_proto))
    j_spec_local = compute_mean_jaccard(true_dom_dev, dec_spec.predict(dev_spec))
    j_exp05_fused = compute_mean_jaccard(true_dom_dev, final_dom_decoder.predict(dev_fused))

    # Reuse exp04 calibrated drivers & severity (plus check if proto_safe improves severity!)
    y_sev_dev, _, _ = encode_labels(dev_examples)
    true_drv_dev = [ex.risk_drivers for ex in dev_examples]
    dev_sources_4 = {**dev_exp03, **dev_groq}
    blended_4 = _train4.combine_sources(dev_sources_4, exp04_bundle["weights"])
    pred_drv = exp04_bundle["drv_decoder"].predict(blended_4["driver_probs"])
    pred_sev = exp04_bundle["sev_cal"].predict(blended_4["severity_cont"])

    summary = {
        "oof_568": {
            "proto_5fold_only_2a": round(oof_proto_jacc, 4),
            "local_specialist_fusion_2a": round(oof_spec_jacc, 4),
        },
        "blend_weights_2a": {"local_specialist": best_w[0], "openai/gpt-oss-120b": best_w[1], "qwen/qwen3.8-27b": best_w[2]},
        "dev_ablation_2a": {
            "exp05_proto_5fold_only": round(j_proto_only, 4),
            "exp05_local_specialist_no_api": round(j_spec_local, 4),
            "exp05_full_hybrid": round(j_exp05_fused, 4),
        },
        "dev_metrics": {
            "task1_mae": round(compute_mae(y_sev_dev, pred_sev), 4),
            "task2a_jaccard": round(j_exp05_fused, 4),
            "task2b_jaccard": round(compute_mean_jaccard(true_drv_dev, pred_drv), 4),
        },
    }
    print(json.dumps(summary, indent=2))

    joblib.dump(
        {
            "blend_weights_2a": best_w,
            "per_domain_calibrator": final_spec_cal,
            "dom_decoder": final_dom_decoder,
            "dec_spec_local": dec_spec,
        },
        MODELS_DIR / "experiment05_bundle.joblib",
    )
    (OUTPUT_DIR / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
