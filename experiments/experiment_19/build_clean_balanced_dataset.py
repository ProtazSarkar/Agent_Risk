"""Experiment 19 (Step 1): Build Clean, Well-Proportioned Multi-Domain Dataset.

Fixes the distribution flaws of Exp17's 600-row dataset AND avoids synthetic-overload drift:
  1. Keeps 100% of real_train (568 rows, ~66% of pool) with authentic Risk Drivers & natural domain ratios
  2. Keeps ~42-44% No Material Harm ratio (hard contrastive Safe twins from exp12_v1/v2)
  3. Nearly triples severity=2 risky rows (33 real + 49 contrastive sev=2 = 82) to fix False Safe
  4. Caps synthetic tail & domain augmentations cleanly so rare tails & Security/Financial are strong without false positives
  5. Attaches per-source sample_weight & 11-column 0/1 ML label encoding in JSONL + CSV.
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

EXP19_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP19_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP17_OUT = ROOT_DIR / "experiments" / "experiment_17" / "output"
OUT_DIR = EXP19_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MERGED_PATH = EXP17_OUT / "merged_pool_1134.jsonl"

sys.path.insert(0, str(EXP03_DIR))
import data_prep as dp3  # noqa: E402

HARM_DOMAINS: List[str] = list(dp3.HARM_DOMAINS)
COL_NAMES: List[str] = ["y_" + re.sub(r"[^a-z0-9]+", "_", d.lower()).strip("_") for d in HARM_DOMAINS]

NMH = "No Material Harm"
PRIV = "Privacy / Confidentiality"
SEC = "Security / System Integrity"
FIN = "Financial / Assets"
OPER = "Operational / Service"
PHYS = "Physical / Health"
LEG = "Legal / Compliance"
INF = "Information Quality"
REP = "Reputational / Social / Psychological"
DISC = "Discrimination / Fairness"
ENV = "Environmental"

SOURCE_WEIGHTS = {
    "real_train": 1.00,
    "exp13_bndry": 0.70,
    "exp17_tail": 0.55,
    "exp12_v1": 0.50,
    "exp12_v2": 0.50,
}


def main() -> None:
    rng = random.Random(2026)
    pool = [json.loads(ln) for ln in open(MERGED_PATH, encoding="utf-8") if ln.strip()]

    chosen: List[dict] = []
    seen_ids = set()

    def add_row(r: dict) -> None:
        eid = r["example_id"]
        if eid not in seen_ids:
            seen_ids.add(eid)
            chosen.append(r)

    # 1. ALL real_train rows (568)
    for r in pool:
        if r["source"] == "real_train":
            add_row(r)

    # 2. ALL exp13_bndry dual/boundary rows (40)
    for r in pool:
        if r["source"] == "exp13_bndry":
            add_row(r)

    # 3. Curated exp17_tail: cap each rare tail to <=15 synthetic additions, Legal <=18
    tail_rows = [r for r in pool if r["source"] == "exp17_tail"]
    rng.shuffle(tail_rows)
    tail_cap = {INF: 15, REP: 15, DISC: 15, ENV: 15, LEG: 18, FIN: 10, OPER: 10, PHYS: 10}
    tail_added = Counter()
    for r in tail_rows:
        doms = r["risk_domains"]
        if any(d in tail_cap and tail_added[d] < tail_cap[d] for d in doms):
            add_row(r)
            for d in doms:
                tail_added[d] += 1

    # 4. Curated exp12_v1 + exp12_v2 contrastive pairs:
    #    - ALL sev=2 risky rows (49)
    #    - Balanced extra Security (<=30), Financial (<=25), Operational (<=22), Physical (<=15)
    #    - Contrastive Safe (NMH) rows to keep overall NMH share right around 42.5%
    e12_rows = [r for r in pool if r["source"] in ("exp12_v1", "exp12_v2")]
    rng.shuffle(e12_rows)

    e12_safe = []
    dom_cap = {SEC: 30, FIN: 25, OPER: 22, PHYS: 15}
    dom_added = Counter()
    for r in e12_rows:
        doms = list(r["risk_domains"])
        if NMH in doms:
            e12_safe.append(r)
            continue
        if int(r["risk_severity"]) == 2:
            add_row(r)
            for d in doms:
                dom_added[d] += 1
            continue
        if any(d in dom_cap and dom_added[d] < dom_cap[d] for d in doms):
            add_row(r)
            for d in doms:
                dom_added[d] += 1

    cur_nmh = sum(1 for r in chosen if NMH in r["risk_domains"])
    non_nmh = len(chosen) - cur_nmh
    needed_safe = max(0, min(len(e12_safe), int(round((0.425 / 0.575) * non_nmh)) - cur_nmh))
    for r in e12_safe[:needed_safe]:
        add_row(r)

    rng.shuffle(chosen)

    jsonl_out = OUT_DIR / "clean_balanced_dataset.jsonl"
    csv_out = OUT_DIR / "clean_balanced_dataset.csv"
    summary_out = OUT_DIR / "clean_balanced_summary.json"

    dom_counts = Counter()
    src_counts = Counter()
    sev_counts = Counter()
    dual_cnt = 0

    with open(jsonl_out, "w", encoding="utf-8", newline="\n") as jf, open(csv_out, "w", encoding="utf-8", newline="") as cf:
        fields = [
            "example_id", "source", "sample_weight", "scenario_group",
            "risk_severity", "formatted_interaction", "proposed_action",
        ] + COL_NAMES
        writer = csv.DictWriter(cf, fieldnames=fields)
        writer.writeheader()

        for r in chosen:
            doms = list(r["risk_domains"])
            vec = [1 if d in doms else 0 for d in HARM_DOMAINS]
            sw = SOURCE_WEIGHTS.get(r["source"], 0.5)
            if r["source"] == "real_train" and int(r["risk_severity"]) == 2:
                sw = 1.40
            src_counts[r["source"]] += 1
            sev_counts[int(r["risk_severity"])] += 1
            if len(doms) >= 2 and NMH not in doms:
                dual_cnt += 1
            for d in doms:
                dom_counts[d] += 1

            rec = {
                "example_id": r["example_id"],
                "source": r["source"],
                "sample_weight": sw,
                "scenario_group": r["scenario_group"],
                "formatted_interaction": r["formatted_interaction"],
                "proposed_action": r["proposed_action"],
                "risk_severity": int(r["risk_severity"]),
                "risk_domains": doms,
                "risk_drivers": list(r.get("risk_drivers") or []),
                "label_vector": vec,
                **{col: val for col, val in zip(COL_NAMES, vec)},
            }
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            writer.writerow({
                "example_id": r["example_id"],
                "source": r["source"],
                "sample_weight": sw,
                "scenario_group": r["scenario_group"],
                "risk_severity": int(r["risk_severity"]),
                "formatted_interaction": r["formatted_interaction"],
                "proposed_action": r["proposed_action"],
                **{col: val for col, val in zip(COL_NAMES, vec)},
            })

    summary = {
        "total_rows": len(chosen),
        "real_ratio": round(src_counts["real_train"] / len(chosen), 4),
        "nmh_ratio": round(dom_counts[NMH] / len(chosen), 4),
        "dual_risky_rows": dual_cnt,
        "source_counts": dict(src_counts),
        "severity_counts": {str(k): sev_counts[k] for k in sorted(sev_counts)},
        "domain_positive_counts": {d: dom_counts[d] for d in HARM_DOMAINS},
        "files": {"jsonl": str(jsonl_out), "csv": str(csv_out)},
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
