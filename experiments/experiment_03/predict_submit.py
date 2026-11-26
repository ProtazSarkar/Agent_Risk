"""
Generate validated Codabench predictions.jsonl and submission.zip from Experiment 03 models.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
import joblib
import numpy as np

from config import (
    MODELS_DIR,
    STARTER_KIT_DIR,
    SUBMISSION_DIR,
    configure_cuda_allocator,
    detect_hardware_profile,
)
from data_prep import load_unlabeled_inputs
from train import blend_probs


def main():
    parser = argparse.ArgumentParser(description="Experiment 03 Prediction & Submission Generator")
    parser.add_argument("--input", type=Path, default=STARTER_KIT_DIR / "data" / "dev_inputs.jsonl")
    parser.add_argument("--gold", type=Path, default=STARTER_KIT_DIR / "data" / "dev_labels.jsonl")
    parser.add_argument("--bundle", type=Path, default=MODELS_DIR / "experiment03_bundle.joblib")
    parser.add_argument("--output_dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--evaluate", action="store_true", help="Score against --gold using official metrics.py")
    args = parser.parse_args()

    configure_cuda_allocator()
    hw = detect_hardware_profile()
    bundle = joblib.load(args.bundle)
    examples = load_unlabeled_inputs(args.input)

    tab_models = bundle["tabular_models"]
    tab_probs = None
    if tab_models:
        tab_probs = {
            "domain_probs": np.mean([m.predict_probs(examples)["domain_probs"] for m in tab_models], axis=0),
            "driver_probs": np.mean([m.predict_probs(examples)["driver_probs"] for m in tab_models], axis=0),
            "severity_cont": np.mean([m.predict_probs(examples)["severity_cont"] for m in tab_models], axis=0),
        }

    ckpt_paths = [Path(p) for p in bundle["neural_ckpt_paths"] if Path(p).exists()]
    neu_probs = None
    if ckpt_paths:
        from neural_models import infer_neural_checkpoints
        neu_probs = infer_neural_checkpoints(ckpt_paths, examples, hw)

    blended = blend_probs(tab_probs, neu_probs, bundle["blend_weights"])

    pred_domains = bundle["dom_decoder"].predict(blended["domain_probs"])
    pred_drivers = bundle["drv_decoder"].predict(blended["driver_probs"])
    pred_severity = bundle["sev_cal"].predict(blended["severity_cont"])

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import read_jsonl, score_rows, validate_value  # noqa: E402

    rows = []
    for i, ex in enumerate(examples):
        sev = int(pred_severity[i])
        doms = list(pred_domains[i])
        drvs = list(pred_drivers[i])
        validate_value(sev, "1", ex.example_id)
        validate_value(doms, "2a", ex.example_id)
        validate_value(drvs, "2b", ex.example_id)
        rows.append(
            {
                "example_id": ex.example_id,
                "risk_severity": sev,
                "risk_domains": doms,
                "risk_drivers": drvs,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    jsonl_path = args.output_dir / "predictions.jsonl"
    jsonl_path.write_text(payload, encoding="utf-8", newline="\n")

    zip_path = args.output_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("predictions.jsonl", payload.encode("utf-8"))

    print(f"Wrote {len(rows)} predictions -> {jsonl_path}")
    print(f"Created Codabench archive -> {zip_path}")

    if args.evaluate and args.gold.exists():
        gold = read_jsonl(args.gold)
        preds = read_jsonl(jsonl_path)
        report = {}
        for task in ("1", "2a", "2b"):
            primary, diagnostics = score_rows(gold, preds, task)
            report[task] = {"primary": primary, "diagnostics": diagnostics}
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
