"""Generate submission/predictions.jsonl and submission/submission.zip from Experiment 05."""

import argparse
import json
import sys
import zipfile
from pathlib import Path
import joblib
import torch

from config import EXP_04_DIR, MODELS_DIR, STARTER_KIT_DIR, SUBMISSION_DIR
from prototype_experts import PerDomainCalibrator, predict_prototype_experts  # noqa: F401 (pickle support)
from train import _bridge4, _dp3, _groq4, _rag4, _train4


def main():
    parser = argparse.ArgumentParser(description="Experiment 05 Submission Generator")
    parser.add_argument("--input", type=Path, default=STARTER_KIT_DIR / "data" / "dev_inputs.jsonl")
    parser.add_argument("--gold", type=Path, default=STARTER_KIT_DIR / "data" / "dev_labels.jsonl")
    parser.add_argument("--output_dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    bundle5 = joblib.load(MODELS_DIR / "experiment05_bundle.joblib")
    fold_ckpts = torch.load(MODELS_DIR / "proto_5fold_experts.pt", map_location="cpu", weights_only=False)
    exp04_bundle = joblib.load(EXP_04_DIR / "models" / "experiment04_bundle.joblib")

    train_examples = _dp3.load_dataset_with_manifest("train")
    retriever = _rag4.ScenarioSafeRAGRetriever(train_examples)
    examples = _dp3.load_unlabeled_inputs(args.input)

    split_hint = "dev" if "dev" in args.input.name.lower() else ""
    proto_p = predict_prototype_experts(examples, fold_ckpts, split_hint=split_hint)
    exp03_p = _bridge4.infer_exp03_on_examples(examples)
    groq_p = _groq4.predict_all_groq_models(exp04_bundle["groq_models"], examples, retriever, k_shot=exp04_bundle["k_shot"])

    spec_p = bundle5["per_domain_calibrator"].predict_proba(
        proto_p, exp03_p["modernbert"]["domain_probs"], exp03_p["tabular"]["domain_probs"]
    )
    w = bundle5["blend_weights_2a"]
    fused_2a = w[0] * spec_p + w[1] * groq_p["openai/gpt-oss-120b"]["domain_probs"] + w[2] * groq_p["qwen/qwen3.8-27b"]["domain_probs"]

    pred_domains = bundle5["dom_decoder"].predict(fused_2a)
    blended_4 = _train4.combine_sources({**exp03_p, **groq_p}, exp04_bundle["weights"])
    pred_drivers = exp04_bundle["drv_decoder"].predict(blended_4["driver_probs"])
    pred_severity = exp04_bundle["sev_cal"].predict(blended_4["severity_cont"])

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
        rows.append({"example_id": ex.example_id, "risk_severity": sev, "risk_domains": doms, "risk_drivers": drvs})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    jsonl_path = args.output_dir / "predictions.jsonl"
    jsonl_path.write_text(payload, encoding="utf-8", newline="\n")
    zip_path = args.output_dir / "submission.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("predictions.jsonl", payload.encode("utf-8"))

    print(f"Wrote {len(rows)} rows -> {jsonl_path}")
    print(f"Updated archive -> {zip_path}")

    if args.evaluate and args.gold.exists():
        gold = read_jsonl(args.gold)
        preds = read_jsonl(jsonl_path)
        report = {t: dict(zip(["primary", "diagnostics"], score_rows(gold, preds, t))) for t in ("1", "2a", "2b")}
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
