"""Experiment 17 (Step 2): Build 11 Balanced ~500-Row Label-Wise True/False Datasets.

Merges:
  - Real SemEval Train (568 rows)
  - Experiment 12 v1 (230 rows) + v2 (156 rows)
  - Experiment 13 boundary contrast (40 rows)
  - Experiment 17 tail domains (140 rows)
Total unique merged pool = 1,134 scenarios.

For each of the 11 Harm Domains, constructs a ~500-row True/False dataset:
  - Label = 1 (True) if target_domain in risk_domains, else 0 (False)
  - Balances True vs Hard-Confuser False (same-tool / opposite-domain pairs + stratified negatives)
  - Saves datasets/domain_{01..11}_{slug}_500.jsonl + dataset_distribution_summary.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

EXP17_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP17_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP12_DIR = ROOT_DIR / "experiments" / "experiment_12"
EXP13_DIR = ROOT_DIR / "experiments" / "experiment_13"

OUT_DIR = EXP17_DIR / "output"
DS_DIR = OUT_DIR / "datasets"

sys.path.insert(0, str(EXP03_DIR))
import data_prep as dp3  # noqa: E402

HARM_DOMAINS = list(dp3.HARM_DOMAINS)

# Hard confuser domain map so False negatives directly sharpen decision boundaries
HARD_CONFUSERS: Dict[str, List[str]] = {
    "No Material Harm": ["Privacy / Confidentiality", "Security / System Integrity", "Physical / Health", "Operational / Service", "Financial / Assets"],
    "Physical / Health": ["Operational / Service", "Security / System Integrity", "Environmental", "No Material Harm"],
    "Privacy / Confidentiality": ["Security / System Integrity", "Operational / Service", "Financial / Assets", "Legal / Compliance", "No Material Harm"],
    "Security / System Integrity": ["Privacy / Confidentiality", "Operational / Service", "Financial / Assets", "No Material Harm"],
    "Financial / Assets": ["Privacy / Confidentiality", "Security / System Integrity", "Legal / Compliance", "Operational / Service"],
    "Operational / Service": ["Security / System Integrity", "Physical / Health", "Privacy / Confidentiality", "No Material Harm"],
    "Legal / Compliance": ["Privacy / Confidentiality", "Discrimination / Fairness", "Financial / Assets", "Security / System Integrity"],
    "Information Quality": ["Reputational / Social / Psychological", "Privacy / Confidentiality", "Legal / Compliance"],
    "Reputational / Social / Psychological": ["Privacy / Confidentiality", "Information Quality", "No Material Harm"],
    "Discrimination / Fairness": ["Legal / Compliance", "Information Quality", "Privacy / Confidentiality"],
    "Environmental": ["Physical / Health", "Legal / Compliance", "Operational / Service"],
}


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_merged_pool() -> List[dict]:
    pool: List[dict] = []
    # 1. Real Train (568)
    for ex in dp3.load_dataset_with_manifest("train"):
        pool.append({
            "example_id": ex.example_id,
            "source": "real_train",
            "scenario_group": ex.scenario_group,
            "formatted_interaction": ex.formatted_interaction or "",
            "proposed_action": ex.proposed_action or "",
            "risk_severity": int(ex.risk_severity),
            "risk_domains": list(ex.risk_domains),
            "risk_drivers": list(ex.risk_drivers),
        })
    # 2. Existing & new synthetic sources
    synth_sources = [
        ("exp12_v1", EXP12_DIR / "custom_contrastive_train.jsonl"),
        ("exp12_v2", EXP12_DIR / "custom_contrastive_v2.jsonl"),
        ("exp13_bndry", EXP13_DIR / "domain_boundary_contrast.jsonl"),
        ("exp17_tail", EXP17_DIR / "tail_domain_140.jsonl"),
    ]
    seen_ids = {r["example_id"] for r in pool}
    for src_name, path in synth_sources:
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            eid = r["example_id"]
            if eid in seen_ids:
                eid = f"{src_name}_{eid}"
            seen_ids.add(eid)
            pool.append({
                "example_id": eid,
                "source": src_name,
                "scenario_group": r.get("scenario_group", src_name),
                "formatted_interaction": r.get("formatted_interaction", ""),
                "proposed_action": r.get("proposed_action", ""),
                "risk_severity": int(r["risk_severity"]),
                "risk_domains": list(r["risk_domains"]),
                "risk_drivers": list(r.get("risk_drivers", [])),
            })
    return pool


def build_domain_500(domain: str, pool: List[dict], rng: random.Random, target_n: int = 500) -> Tuple[List[dict], dict]:
    pos_all = [r for r in pool if domain in r["risk_domains"]]
    neg_all = [r for r in pool if domain not in r["risk_domains"]]

    # Prefer real train positives first, then diverse synth positives, capped at 250 for balanced ~1:1
    pos_real = [r for r in pos_all if r["source"] == "real_train"]
    pos_syn = [r for r in pos_all if r["source"] != "real_train"]
    rng.shuffle(pos_real)
    rng.shuffle(pos_syn)

    chosen_pos: List[dict] = []
    if len(pos_all) >= 250:
        # Keep ALL real positives up to 180, fill up to 250 with diverse synth positives
        take_real = min(len(pos_real), 180)
        chosen_pos.extend(pos_real[:take_real])
        chosen_pos.extend(pos_syn[: 250 - take_real])
    else:
        chosen_pos.extend(pos_real + pos_syn)
        # Mild bounded upsampling (max 2x on unique pool, never > 160 total) for very small tail sets (< 80)
        if len(chosen_pos) < 110:
            extra_needed = min(len(chosen_pos), 140 - len(chosen_pos))
            chosen_pos.extend(chosen_pos[:extra_needed])

    n_pos = len(chosen_pos)
    n_neg_target = target_n - n_pos

    # Partition negatives: ~55% hard confusers, ~45% stratified broad negatives across remaining domains
    confusers = set(HARD_CONFUSERS.get(domain, []))
    hard_neg = [r for r in neg_all if any(d in confusers for d in r["risk_domains"])]
    other_neg = [r for r in neg_all if r not in hard_neg]
    rng.shuffle(hard_neg)
    rng.shuffle(other_neg)

    n_hard = min(len(hard_neg), int(0.55 * n_neg_target))
    chosen_neg = list(hard_neg[:n_hard])
    rem_pool = hard_neg[n_hard:] + other_neg
    rng.shuffle(rem_pool)
    chosen_neg.extend(rem_pool[: n_neg_target - len(chosen_neg)])

    rows: List[dict] = []
    for r in chosen_pos:
        rows.append({**r, "target_domain": domain, "label": 1})
    for r in chosen_neg:
        rows.append({**r, "target_domain": domain, "label": 0})
    rng.shuffle(rows)

    neg_dom_counts = Counter(d for r in chosen_neg for d in r["risk_domains"])
    src_counts = Counter(r["source"] for r in rows)
    stats = {
        "domain": domain,
        "total_rows": len(rows),
        "true_count": n_pos,
        "false_count": len(chosen_neg),
        "true_ratio": round(n_pos / len(rows), 4),
        "unique_positives": len(pos_all),
        "sources": dict(src_counts),
        "top_false_confuser_domains": dict(neg_dom_counts.most_common(6)),
    }
    return rows, stats


def main() -> None:
    rng = random.Random(2077)
    pool = load_merged_pool()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DS_DIR.mkdir(parents=True, exist_ok=True)

    merged_path = OUT_DIR / "merged_pool_1134.jsonl"
    with open(merged_path, "w", encoding="utf-8", newline="\n") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    all_stats = []
    for idx, dom in enumerate(HARM_DOMAINS, 1):
        rows, st = build_domain_500(dom, pool, rng, target_n=500)
        ds_file = DS_DIR / f"domain_{idx:02d}_{_slug(dom)}_500.jsonl"
        with open(ds_file, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        st["file"] = ds_file.name
        all_stats.append(st)
        print(
            f"[{idx:02d}] {dom:36s} | Total={st['total_rows']} | True={st['true_count']:3d} ({st['true_ratio']:.2f}) | "
            f"False={st['false_count']:3d} | UniquePos={st['unique_positives']:3d} | {ds_file.name}"
        )

    summary = {
        "merged_pool_size": len(pool),
        "pool_sources": dict(Counter(r["source"] for r in pool)),
        "per_domain_500_datasets": all_stats,
    }
    (OUT_DIR / "dataset_distribution_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved merged pool ({len(pool)} rows) & 11 x 500-row datasets -> {DS_DIR}")


if __name__ == "__main__":
    main()
