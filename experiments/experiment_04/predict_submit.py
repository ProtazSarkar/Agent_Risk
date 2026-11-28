"""Generate submission/predictions.jsonl and submission/submission.zip from Experiment 04."""

import argparse
import json
import sys
import zipfile
from pathlib import Path
import joblib

from config import (
    MODELS_DIR,
    STARTER_KIT_DIR,
    SUBMISSION_DIR,
)
from exp03_bridge import infer_exp03_on_examples
from groq_predictor import predict_all_groq_models
from rag_retriever import ScenarioSafeRAGRetriever, load_dataset_with_manifest, load_unlabeled_inputs
from train import combine_sources  # also registers exp03_jaccard_decoder in sys.modules for joblib.load


def main():
    parser = argparse.ArgumentParser(description="Experiment 04 Submission Generator")
    parser.add_argument("--input", type=Path, default=STARTER_KIT_DIR / "data" / "dev_inputs.jsonl")
    parser.add_argument("--gold", type=Path, default=STARTER_KIT_DIR / "data" / "dev_labels.jsonl")
    parser.add_argument("--bundle", type=Path, default=MODELS_DIR / "experiment04_bundle.joblib")
    parser.add_argument("--output_dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    bundle = joblib.load(args.bundle)
    train_examples = load_dataset_with_manifest("train")
    retriever = ScenarioSafeRAGRetriever(train_examples)

    examples = load_unlabeled_inputs(args.input)
    sources = infer_exp03_on_examples(examples)
    groq_preds = predict_all_groq_models(bundle["groq_models"], examples, retriever, k_shot=bundle["k_shot"])
    for m_id, m_preds in groq_preds.items():
        sources[m_id] = m_preds

    blended = combine_sources(sources, bundle["weights"])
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

    print(f"Wrote {len(rows)} rows -> {jsonl_path}")
    print(f"Updated archive -> {zip_path}")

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
