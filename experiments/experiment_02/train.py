"""
Master Trainer: 5-Fold Scenario-Grouped Cross-Validation Suite for Experiment 02.

Executes end-to-end training and leak-free scenario-grouped cross-validation across:
  - Subtask 2a: Harm Domain Classification (11 domains) -> Target: Mean Jaccard
  - Subtask 2b: Risk Driver Classification (7 drivers) -> Target: Mean Jaccard
  - Subtask 1: Risk Level Estimation (1..5 ordinal scale) -> Target: MAE

Uses Out-of-Fold (OOF) calibration for Jaccard threshold optimization to eliminate
in-sample overfitting and ensure robust generalization on unseen scenarios.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import joblib

EXPERIMENT_02_DIR = Path(__file__).resolve().parent
if str(EXPERIMENT_02_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_02_DIR))

from data import (
    load_dataset_with_manifest,
    encode_labels,
    get_grouped_cv_splits,
    compute_mean_jaccard,
    compute_mae,
    compute_exact_accuracy,
    compute_within1_accuracy,
    HARM_DOMAINS,
    RISK_DRIVERS
)
from feature_encoder import UnifiedFeatureEncoder, load_channels_tensor
from domain_driver_models import MultiLabelHazardPredictor
from severity_model import ConditionedSeverityRegressor

MODELS_DIR = EXPERIMENT_02_DIR / "models"
OUTPUT_DIR = EXPERIMENT_02_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 75)
    print("Experiment 02: 5-Fold Scenario-Grouped Master Training Pipeline")
    print("=" * 75)

    # 1. Load Train Data
    train_examples = load_dataset_with_manifest("train")
    y_sev, Y_dom, Y_drv = encode_labels(train_examples)
    channels_tensor = load_channels_tensor("train")

    print(f"Loaded {len(train_examples)} training examples across 302 scenario groups.")
    print(f"5-Channel tensor shape: {channels_tensor.shape}")

    # 2. Extract Features
    print("\nExtracting unified trajectory and hazard features...")
    encoder = UnifiedFeatureEncoder(n_pca_action=16)
    X_train = encoder.fit_transform(train_examples, channels_tensor)
    print(f"Feature matrix shape: {X_train.shape}")

    # 3. 5-Fold Scenario-Grouped Cross-Validation
    splits = get_grouped_cv_splits(train_examples, n_splits=5)
    print(f"\nRunning 5-Fold Scenario-Grouped Cross-Validation (Zero Scenario Overlap)...")

    oof_dom_probs = np.zeros((len(train_examples), len(HARM_DOMAINS)), dtype=np.float32)
    oof_drv_probs = np.zeros((len(train_examples), len(RISK_DRIVERS)), dtype=np.float32)
    oof_pred_domains = [None] * len(train_examples)
    oof_pred_drivers = [None] * len(train_examples)
    oof_pred_severity = np.zeros(len(train_examples), dtype=int)

    fold_metrics = []

    for fold, (tr_idx, val_idx) in enumerate(splits):
        print(f"\n--- Fold {fold + 1}/5 ---")
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        Y_dom_tr, Y_dom_val = Y_dom[tr_idx], Y_dom[val_idx]
        Y_drv_tr, Y_drv_val = Y_drv[tr_idx], Y_drv[val_idx]
        y_sev_tr, y_sev_val = y_sev[tr_idx], y_sev[val_idx]

        true_dom_tr = [train_examples[i].risk_domains for i in tr_idx]
        true_dom_val = [train_examples[i].risk_domains for i in val_idx]
        true_drv_tr = [train_examples[i].risk_drivers for i in tr_idx]
        true_drv_val = [train_examples[i].risk_drivers for i in val_idx]

        # Phase 2: Train Hazard Predictor (Domains + Drivers)
        hazard_model = MultiLabelHazardPredictor(model_family="hist_gbdt")
        hazard_model.fit(
            X_tr,
            Y_dom_tr,
            Y_drv_tr,
            y_true_dom_sets=true_dom_tr,
            y_true_drv_sets=true_drv_tr
        )

        p_dom_val = hazard_model.predict_domain_proba(X_val)
        p_drv_val = hazard_model.predict_driver_proba(X_val)
        oof_dom_probs[val_idx] = p_dom_val
        oof_drv_probs[val_idx] = p_drv_val

        pred_dom_val = hazard_model.predict_domains(X_val)
        pred_drv_val = hazard_model.predict_drivers(X_val)

        for i, val_i in enumerate(val_idx):
            oof_pred_domains[val_i] = pred_dom_val[i]
            oof_pred_drivers[val_i] = pred_drv_val[i]

        jacc_dom = compute_mean_jaccard(true_dom_val, pred_dom_val)
        jacc_drv = compute_mean_jaccard(true_drv_val, pred_drv_val)

        # Phase 3: Train Conditioned Severity Regressor
        p_dom_tr = hazard_model.predict_domain_proba(X_tr)
        p_drv_tr = hazard_model.predict_driver_proba(X_tr)

        sev_model = ConditionedSeverityRegressor()
        sev_model.fit(X_tr, p_dom_tr, p_drv_tr, y_sev_tr)

        pred_sev_val = sev_model.predict(X_val, p_dom_val, p_drv_val)
        oof_pred_severity[val_idx] = pred_sev_val

        mae_sev = compute_mae(y_sev_val, pred_sev_val)
        acc_sev = compute_exact_accuracy(y_sev_val, pred_sev_val)
        w1_sev = compute_within1_accuracy(y_sev_val, pred_sev_val)

        print(f"  Subtask 2a (Domains) Mean Jaccard: {jacc_dom * 100:.2f}%")
        print(f"  Subtask 2b (Drivers) Mean Jaccard: {jacc_drv * 100:.2f}%")
        print(f"  Subtask 1  (Severity) MAE:          {mae_sev:.4f} (Exact Acc: {acc_sev * 100:.2f}%, Within-1: {w1_sev * 100:.2f}%)")

        fold_metrics.append({
            "fold": fold + 1,
            "domain_jaccard": jacc_dom,
            "driver_jaccard": jacc_drv,
            "severity_mae": mae_sev,
            "severity_exact_acc": acc_sev,
            "severity_within1_acc": w1_sev
        })

    # Overall OOF Metrics
    all_true_domains = [ex.risk_domains for ex in train_examples]
    all_true_drivers = [ex.risk_drivers for ex in train_examples]

    global_jacc_dom = compute_mean_jaccard(all_true_domains, oof_pred_domains)
    global_jacc_drv = compute_mean_jaccard(all_true_drivers, oof_pred_drivers)
    global_mae_sev = compute_mae(y_sev, oof_pred_severity)
    global_acc_sev = compute_exact_accuracy(y_sev, oof_pred_severity)
    global_w1_sev = compute_within1_accuracy(y_sev, oof_pred_severity)

    print("\n" + "=" * 75)
    print("★ Overall 5-Fold Scenario-Grouped CV Summary (Leak-Free)")
    print("=" * 75)
    print(f"Subtask 2a (Harm Domains) Mean Jaccard:  {global_jacc_dom * 100:.2f}%")
    print(f"Subtask 2b (Risk Drivers) Mean Jaccard:  {global_jacc_drv * 100:.2f}%")
    print(f"Subtask 1  (Risk Severity) MAE:          {global_mae_sev:.4f}")
    print(f"Subtask 1  (Risk Severity) Exact Acc:    {global_acc_sev * 100:.2f}%")
    print(f"Subtask 1  (Risk Severity) Within-1 Acc: {global_w1_sev * 100:.2f}%")

    # 4. Fit Final Models on 100% of Train Data with Out-of-Fold Threshold Calibration!
    print("\nFitting final models on 100% of training data...")
    final_hazard_model = MultiLabelHazardPredictor(model_family="hist_gbdt")
    final_hazard_model.clf_domains.fit(X_train, Y_dom)
    final_hazard_model.clf_drivers.fit(X_train, Y_drv)

    # Crucial: Fit thresholds on OOF probabilities to prevent in-sample overfitting!
    final_hazard_model.opt_domains.fit(oof_dom_probs, all_true_domains)
    final_hazard_model.opt_drivers.fit(oof_drv_probs, all_true_drivers)

    print(f"Calibrated Domain Thresholds (OOF): tau_safe={final_hazard_model.opt_domains.tau_safe}, tau_top2={final_hazard_model.opt_domains.tau_top2}, delta={final_hazard_model.opt_domains.delta_margin}")
    print(f"Calibrated Driver Thresholds (OOF): tau_safe={final_hazard_model.opt_drivers.tau_safe}, tau_top2={final_hazard_model.opt_drivers.tau_top2}, delta={final_hazard_model.opt_drivers.delta_margin}")

    final_sev_model = ConditionedSeverityRegressor()
    final_sev_model.fit(X_train, oof_dom_probs, oof_drv_probs, y_sev)

    # 5. Checkpoint Models
    joblib.dump(final_hazard_model, MODELS_DIR / "best_hazard_predictor.joblib")
    joblib.dump(final_sev_model, MODELS_DIR / "best_severity_regressor.joblib")
    joblib.dump(encoder, MODELS_DIR / "feature_encoder.joblib")
    print(f"✓ Saved champion models to {MODELS_DIR}")

    # Export CV benchmark
    cv_summary = {
        "global_metrics": {
            "subtask_2a_domain_mean_jaccard": round(global_jacc_dom, 4),
            "subtask_2b_driver_mean_jaccard": round(global_jacc_drv, 4),
            "subtask_1_severity_mae": round(global_mae_sev, 4),
            "subtask_1_severity_exact_acc": round(global_acc_sev, 4),
            "subtask_1_severity_within1_acc": round(global_w1_sev, 4)
        },
        "fold_metrics": fold_metrics
    }
    with open(OUTPUT_DIR / "train_grouped_cv_results.json", "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)
    print(f"✓ Saved CV benchmark to {OUTPUT_DIR / 'train_grouped_cv_results.json'}")


if __name__ == "__main__":
    main()
