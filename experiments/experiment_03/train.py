"""
Master 5-Fold Scenario-Grouped CV Trainer & OOF Stacker for Experiment 03.

Supports three execution modes:
  - tabular : Fast CPU Multi-Channel TF-IDF + Structural GBDT/Linear (~10 seconds)
  - neural  : VRAM-safe Multi-Task Transformer (ModernBERT-base / DeBERTa-v3-base)
  - full    : Both Tabular + Neural across identical folds + OOF blend + Expected-Jaccard decoding
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
import joblib
import numpy as np
from sklearn.metrics import cohen_kappa_score

from config import (
    MODELS_DIR,
    OUTPUT_DIR,
    TrainConfig,
    configure_cuda_allocator,
    detect_hardware_profile,
)
from data_prep import (
    AgentRiskExample,
    HARM_DOMAINS,
    RISK_DRIVERS,
    compute_exact_accuracy,
    compute_mae,
    compute_mean_jaccard,
    compute_within1_accuracy,
    encode_labels,
    get_grouped_cv_splits,
    load_dataset_with_manifest,
)
from jaccard_decoder import ExpectedJaccardDecoder, OrdinalSeverityCalibrator
from tabular_models import MultiChannelTabularModel


def blend_probs(
    tab: Optional[Dict[str, np.ndarray]],
    neu: Optional[Dict[str, np.ndarray]],
    weights: Dict[str, float],
) -> Dict[str, np.ndarray]:
    if neu is None:
        assert tab is not None
        return tab
    if tab is None:
        return neu
    wd, wr, ws = weights["domain"], weights["driver"], weights["severity"]
    return {
        "domain_probs": wd * neu["domain_probs"] + (1.0 - wd) * tab["domain_probs"],
        "driver_probs": wr * neu["driver_probs"] + (1.0 - wr) * tab["driver_probs"],
        "severity_cont": ws * neu["severity_cont"] + (1.0 - ws) * tab["severity_cont"],
    }


def _evaluate_predictions(
    examples: List[AgentRiskExample],
    probs: Dict[str, np.ndarray],
    dom_decoder: ExpectedJaccardDecoder,
    drv_decoder: ExpectedJaccardDecoder,
    sev_cal: OrdinalSeverityCalibrator,
) -> Dict[str, float]:
    y_sev, _, _ = encode_labels(examples)
    true_dom = [ex.risk_domains for ex in examples]
    true_drv = [ex.risk_drivers for ex in examples]

    pred_dom = dom_decoder.predict(probs["domain_probs"])
    pred_drv = drv_decoder.predict(probs["driver_probs"])
    pred_sev = sev_cal.predict(probs["severity_cont"])

    return {
        "task1_mae": round(compute_mae(y_sev, pred_sev), 4),
        "task1_exact_acc": round(compute_exact_accuracy(y_sev, pred_sev), 4),
        "task1_within1_acc": round(compute_within1_accuracy(y_sev, pred_sev), 4),
        "task1_qwk": round(float(cohen_kappa_score(y_sev, pred_sev, weights="quadratic")), 4),
        "task2a_jaccard": round(compute_mean_jaccard(true_dom, pred_dom), 4),
        "task2b_jaccard": round(compute_mean_jaccard(true_drv, pred_drv), 4),
    }


def _optimize_blend_weights(
    oof_tab: Dict[str, np.ndarray],
    oof_neu: Dict[str, np.ndarray],
    val_examples: List[AgentRiskExample],
) -> Dict[str, float]:
    """Selects OOF blend weights w in [0, 1] favoring neural + tabular complementarity."""
    y_sev, _, _ = encode_labels(val_examples)
    true_dom = [ex.risk_domains for ex in val_examples]
    true_drv = [ex.risk_drivers for ex in val_examples]
    grid = [0.0, 0.25, 0.40, 0.55, 0.70, 0.80, 0.90, 1.0]

    best_wd, best_j2a = 0.75, -1.0
    for w in grid:
        p = w * oof_neu["domain_probs"] + (1.0 - w) * oof_tab["domain_probs"]
        dec = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(p, true_dom)
        j = compute_mean_jaccard(true_dom, dec.predict(p))
        if j > best_j2a:
            best_j2a, best_wd = j, w

    best_wr, best_j2b = 0.75, -1.0
    for w in grid:
        p = w * oof_neu["driver_probs"] + (1.0 - w) * oof_tab["driver_probs"]
        dec = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(p, true_drv)
        j = compute_mean_jaccard(true_drv, dec.predict(p))
        if j > best_j2b:
            best_j2b, best_wr = j, w

    best_ws, best_mae = 0.75, 999.0
    for w in grid:
        s = w * oof_neu["severity_cont"] + (1.0 - w) * oof_tab["severity_cont"]
        cal = OrdinalSeverityCalibrator().fit(s, y_sev)
        m = compute_mae(y_sev, cal.predict(s))
        if m < best_mae:
            best_mae, best_ws = m, w

    return {"domain": best_wd, "driver": best_wr, "severity": best_ws}


def main():
    parser = argparse.ArgumentParser(description="Experiment 03 Trainer")
    parser.add_argument("--mode", choices=["tabular", "neural", "full"], default="full")
    parser.add_argument("--backbone", choices=["modernbert", "deberta", "bge", "minilm"], default="modernbert")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--max_length", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--max_folds", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_cuda_allocator()
    hw = detect_hardware_profile()
    cfg = TrainConfig(
        backbone_key=args.backbone,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_folds=args.max_folds,
        seed=args.seed,
    ).resolve_for_hardware(hw)

    use_neural = args.mode in ("neural", "full")
    if use_neural:
        from neural_models import infer_neural_checkpoints, train_transformer_fold

    print("=" * 72)
    print(f"Experiment 03 | mode={args.mode} | device={hw.device} ({hw.gpu_name}, {hw.vram_gb} GB)")
    if use_neural:
        print(
            f"Backbone={cfg.model_name} | max_len={cfg.max_length} | batch={cfg.batch_size}x{cfg.grad_accum} | "
            f"bf16={hw.supports_bf16} | grad_ckpt={cfg.use_grad_checkpointing}"
        )
    print("=" * 72)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_examples = load_dataset_with_manifest("train")
    y_sev, Y_dom, Y_drv = encode_labels(train_examples)
    splits = get_grouped_cv_splits(train_examples, n_splits=cfg.n_splits, seed=cfg.seed)
    active_splits = splits[: min(cfg.max_folds, len(splits))]

    eval_mask = np.zeros(len(train_examples), dtype=bool)
    oof_tab_dom = np.zeros((len(train_examples), len(HARM_DOMAINS)), dtype=np.float32)
    oof_tab_drv = np.zeros((len(train_examples), len(RISK_DRIVERS)), dtype=np.float32)
    oof_tab_sev = np.zeros(len(train_examples), dtype=np.float32)

    oof_neu_dom = np.zeros((len(train_examples), len(HARM_DOMAINS)), dtype=np.float32)
    oof_neu_drv = np.zeros((len(train_examples), len(RISK_DRIVERS)), dtype=np.float32)
    oof_neu_sev = np.zeros(len(train_examples), dtype=np.float32)

    tabular_models: List[MultiChannelTabularModel] = []
    neural_ckpts: List[Path] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(active_splits):
        print(f"\n--- Fold {fold_idx + 1}/{len(active_splits)} (train={len(tr_idx)}, val={len(val_idx)}) ---")
        eval_mask[val_idx] = True
        tr_ex = [train_examples[i] for i in tr_idx]
        val_ex = [train_examples[i] for i in val_idx]

        if args.mode in ("tabular", "full"):
            tab = MultiChannelTabularModel(random_state=cfg.seed + fold_idx)
            tab.fit(tr_ex, Y_dom[tr_idx], Y_drv[tr_idx], y_sev[tr_idx])
            val_tab = tab.predict_probs(val_ex)
            oof_tab_dom[val_idx] = val_tab["domain_probs"]
            oof_tab_drv[val_idx] = val_tab["driver_probs"]
            oof_tab_sev[val_idx] = val_tab["severity_cont"]
            tabular_models.append(tab)

        if use_neural:
            ckpt_path = MODELS_DIR / f"neural_{cfg.backbone_key}_fold{fold_idx}.pt"
            oof_cache = MODELS_DIR / f"neural_{cfg.backbone_key}_fold{fold_idx}_oof.npz"
            if args.resume and ckpt_path.exists() and oof_cache.exists():
                cached = np.load(oof_cache)
                val_neu = {
                    "domain_probs": cached["domain_probs"],
                    "driver_probs": cached["driver_probs"],
                    "severity_cont": cached["severity_cont"],
                }
                print(f"  Resumed cached fold checkpoint: {ckpt_path.name}")
            else:
                val_neu, _ = train_transformer_fold(
                    fold_idx=fold_idx,
                    train_examples=tr_ex,
                    val_examples=val_ex,
                    Y_dom_tr=Y_dom[tr_idx],
                    Y_drv_tr=Y_drv[tr_idx],
                    y_sev_tr=y_sev[tr_idx],
                    Y_dom_val=Y_dom[val_idx],
                    Y_drv_val=Y_drv[val_idx],
                    y_sev_val=y_sev[val_idx],
                    cfg=cfg,
                    hw=hw,
                    save_path=ckpt_path,
                )
                np.savez(oof_cache, **val_neu)
            oof_neu_dom[val_idx] = val_neu["domain_probs"]
            oof_neu_drv[val_idx] = val_neu["driver_probs"]
            oof_neu_sev[val_idx] = val_neu["severity_cont"]
            neural_ckpts.append(ckpt_path)

    eval_examples = [train_examples[i] for i in np.where(eval_mask)[0]]
    oof_tab = (
        {"domain_probs": oof_tab_dom[eval_mask], "driver_probs": oof_tab_drv[eval_mask], "severity_cont": oof_tab_sev[eval_mask]}
        if args.mode in ("tabular", "full")
        else None
    )
    oof_neu = (
        {"domain_probs": oof_neu_dom[eval_mask], "driver_probs": oof_neu_drv[eval_mask], "severity_cont": oof_neu_sev[eval_mask]}
        if use_neural
        else None
    )

    if args.mode == "full":
        assert oof_tab is not None and oof_neu is not None
        blend_weights = _optimize_blend_weights(oof_tab, oof_neu, eval_examples)
    elif args.mode == "neural":
        blend_weights = {"domain": 1.0, "driver": 1.0, "severity": 1.0}
    else:
        blend_weights = {"domain": 0.0, "driver": 0.0, "severity": 0.0}

    oof_blended = blend_probs(oof_tab, oof_neu, blend_weights)

    true_dom_eval = [ex.risk_domains for ex in eval_examples]
    true_drv_eval = [ex.risk_drivers for ex in eval_examples]
    y_sev_eval, _, _ = encode_labels(eval_examples)

    dom_decoder = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_blended["domain_probs"], true_dom_eval)
    drv_decoder = ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(oof_blended["driver_probs"], true_drv_eval)
    sev_cal = OrdinalSeverityCalibrator().fit(oof_blended["severity_cont"], y_sev_eval)

    oof_metrics = _evaluate_predictions(eval_examples, oof_blended, dom_decoder, drv_decoder, sev_cal)
    print("\n=== OOF Scenario-Grouped CV Metrics ===")
    print(json.dumps({"blend_weights": blend_weights, "oof": oof_metrics}, indent=2))

    dev_examples = load_dataset_with_manifest("dev")
    dev_tab = None
    if tabular_models:
        dev_tab = {
            "domain_probs": np.mean([m.predict_probs(dev_examples)["domain_probs"] for m in tabular_models], axis=0),
            "driver_probs": np.mean([m.predict_probs(dev_examples)["driver_probs"] for m in tabular_models], axis=0),
            "severity_cont": np.mean([m.predict_probs(dev_examples)["severity_cont"] for m in tabular_models], axis=0),
        }
    dev_neu = infer_neural_checkpoints(neural_ckpts, dev_examples, hw) if neural_ckpts else None
    dev_blended = blend_probs(dev_tab, dev_neu, blend_weights)
    dev_metrics = _evaluate_predictions(dev_examples, dev_blended, dom_decoder, drv_decoder, sev_cal)

    print("\n=== Held-Out Dev Metrics (N=143) ===")
    print(json.dumps(dev_metrics, indent=2))

    bundle_path = MODELS_DIR / "experiment03_bundle.joblib"
    joblib.dump(
        {
            "mode": args.mode,
            "backbone_key": cfg.backbone_key,
            "model_name": cfg.model_name,
            "tabular_models": tabular_models,
            "neural_ckpt_paths": [str(p) for p in neural_ckpts],
            "blend_weights": blend_weights,
            "dom_decoder": dom_decoder,
            "drv_decoder": drv_decoder,
            "sev_cal": sev_cal,
        },
        bundle_path,
    )

    summary = {
        "mode": args.mode,
        "hardware": {"device": hw.device, "gpu_name": hw.gpu_name, "vram_gb": hw.vram_gb, "bf16": hw.supports_bf16},
        "config": {"backbone": cfg.model_name, "max_length": cfg.max_length, "epochs": cfg.epochs, "folds": len(active_splits)},
        "blend_weights": blend_weights,
        "oof_metrics": oof_metrics,
        "dev_metrics": dev_metrics,
    }
    (OUTPUT_DIR / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved bundle -> {bundle_path}")
    print(f"Saved metrics -> {OUTPUT_DIR / 'benchmark_results.json'}")


if __name__ == "__main__":
    main()
