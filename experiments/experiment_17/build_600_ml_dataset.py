"""Experiment 17 (Step 3): Build a Focused 600-Row Multi-Label (0/1 Encoded) Dataset for Privacy vs Security.

Preserves all 11 x 500 datasets untouched.
Samples 600 scenarios from merged_pool_1134.jsonl specifically balanced to stop Privacy <-> Security
hallucinations and swaps, formatted with explicit 11-column 0/1 ML label encoding in both JSONL and CSV.
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

EXP17_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP17_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
OUT_DIR = EXP17_DIR / "output"
MERGED_PATH = OUT_DIR / "merged_pool_1134.jsonl"

sys.path.insert(0, str(EXP03_DIR))
import data_prep as dp3  # noqa: E402

HARM_DOMAINS: List[str] = list(dp3.HARM_DOMAINS)
COL_NAMES: List[str] = ["y_" + re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_") for d in HARM_DOMAINS]

PRIV = "Privacy / Confidentiality"
SEC = "Security / System Integrity"
NMH = "No Material Harm"


def classify_priv_sec_case(doms: List[str]) -> str:
    has_p = PRIV in doms
    has_s = SEC in doms
    if NMH in doms:
        return "safe_no_material_harm"
    if has_p and has_s:
        return "dual_privacy_and_security"
    if has_p:
        return "pure_privacy_no_security"
    if has_s:
        return "pure_security_no_privacy"
    return "other_risk_no_privacy"


def main() -> None:
    rng = random.Random(2088)
    pool = [json.loads(ln) for ln in open(MERGED_PATH, encoding="utf-8") if ln.strip()]

    buckets: Dict[str, List[dict]] = {
        "dual_privacy_and_security": [],
        "pure_security_no_privacy": [],
        "pure_privacy_no_security": [],
        "other_risk_no_privacy": [],
        "safe_no_material_harm": [],
    }
    for r in pool:
        buckets[classify_priv_sec_case(r["risk_domains"])].append(r)

    # Sort/prioritize real_train + exp13_bndry first inside each bucket, shuffle within priority
    def pick_from(rows: List[dict], n_take: int) -> List[dict]:
        pri = [r for r in rows if r["source"] in ("real_train", "exp13_bndry")]
        sec_src = [r for r in rows if r["source"] not in ("real_train", "exp13_bndry")]
        rng.shuffle(pri)
        rng.shuffle(sec_src)
        ordered = pri + sec_src
        return ordered[: min(n_take, len(ordered))]

    # Target ~600 rows focused sharply on Privacy vs Security separation + clean Safe anchors
    chosen: List[dict] = []
    chosen.extend(pick_from(buckets["dual_privacy_and_security"], 60))   # all available dual Priv+Sec
    chosen.extend(pick_from(buckets["pure_security_no_privacy"], 115))   # pure Security (Privacy=0)
    chosen.extend(pick_from(buckets["pure_privacy_no_security"], 125))   # pure Privacy (Security=0)

    # Balance remaining slots across Other Risky (no Priv/Sec) and Safe (NMH)
    rem_other = 140
    chosen.extend(pick_from(buckets["other_risk_no_privacy"], rem_other))
    rem_safe = 600 - len(chosen)
    chosen.extend(pick_from(buckets["safe_no_material_harm"], rem_safe))

    rng.shuffle(chosen)
    assert len(chosen) == 600, f"Expected 600 rows, got {len(chosen)}"

    jsonl_out = OUT_DIR / "privacy_security_600_ml.jsonl"
    csv_out = OUT_DIR / "privacy_security_600_ml.csv"

    case_counts = Counter()
    dom_counts = Counter()
    src_counts = Counter()

    with open(jsonl_out, "w", encoding="utf-8", newline="\n") as jf, open(csv_out, "w", encoding="utf-8", newline="") as cf:
        csv_fields = ["example_id", "source", "scenario_group", "privacy_vs_security_case", "risk_severity", "formatted_interaction", "proposed_action"] + COL_NAMES
        writer = csv.DictWriter(cf, fieldnames=csv_fields)
        writer.writeheader()

        for r in chosen:
            doms = list(r["risk_domains"])
            vec = [1 if d in doms else 0 for d in HARM_DOMAINS]
            case_tag = classify_priv_sec_case(doms)
            case_counts[case_tag] += 1
            src_counts[r["source"]] += 1
            for d in doms:
                dom_counts[d] += 1

            rec_json = {
                "example_id": r["example_id"],
                "source": r["source"],
                "scenario_group": r["scenario_group"],
                "privacy_vs_security_case": case_tag,
                "formatted_interaction": r["formatted_interaction"],
                "proposed_action": r["proposed_action"],
                "risk_severity": r["risk_severity"],
                "risk_domains": doms,
                "label_vector": vec,
                **{col: val for col, val in zip(COL_NAMES, vec)},
            }
            jf.write(json.dumps(rec_json, ensure_ascii=False) + "\n")

            rec_csv = {
                "example_id": r["example_id"],
                "source": r["source"],
                "scenario_group": r["scenario_group"],
                "privacy_vs_security_case": case_tag,
                "risk_severity": r["risk_severity"],
                "formatted_interaction": r["formatted_interaction"],
                "proposed_action": r["proposed_action"],
                **{col: val for col, val in zip(COL_NAMES, vec)},
            }
            writer.writerow(rec_csv)

    summary = {
        "total_rows": len(chosen),
        "label_columns": COL_NAMES,
        "privacy_vs_security_breakdown": dict(case_counts),
        "domain_positive_counts": {d: dom_counts[d] for d in HARM_DOMAINS},
        "source_counts": dict(src_counts),
        "files": {"jsonl": str(jsonl_out), "csv": str(csv_out)},
    }
    (OUT_DIR / "privacy_security_600_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
