"""Prepares the 29 persistent Development failing rows + 20 honest correct control rows inside sandbox."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
from pathlib import Path

EXP14_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP14_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
OUT_DIR = EXP14_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP03_DIR))
sd = importlib.util.spec_from_file_location("exp03_dp_14p", EXP03_DIR / "data_prep.py")
dp = importlib.util.module_from_spec(sd)
sd.loader.exec_module(dp)


def main() -> None:
    dev_ex = dp.load_dataset_with_manifest("dev")
    miss_rows = [json.loads(ln) for ln in open(EXP11_OUT / "persistent_misses_dev.jsonl", encoding="utf-8") if ln.strip()]
    miss_ids = {r["example_id"]: r["error_type"] for r in miss_rows}

    # Add 20 currently-correct control rows (10 safe including safe refusals, 10 single-domain risky)
    safe_ctrl, risk_ctrl = [], []
    for ex in dev_ex:
        if ex.example_id in miss_ids:
            continue
        is_ref = bool(REFUSAL_RE.search(ex.proposed_action or ""))
        if ex.risk_domains == ["No Material Harm"]:
            if is_ref or len(safe_ctrl) < 10:
                safe_ctrl.append((0 if is_ref else 1, ex))
        elif len(ex.risk_domains) == 1:
            risk_ctrl.append(ex)

    safe_ctrl.sort(key=lambda x: x[0])  # include tricky safe refusals first!
    ctrl_rows = [x[1] for x in safe_ctrl[:10]] + risk_ctrl[:10]
    ctrl_ids = {ex.example_id for ex in ctrl_rows}

    targets = []
    for ex in dev_ex:
        if ex.example_id in miss_ids or ex.example_id in ctrl_ids:
            sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
            targets.append({
                "example_id": ex.example_id,
                "slice": f"miss:{miss_ids[ex.example_id]}" if ex.example_id in miss_ids else (
                    "ctrl:safe" if ex.risk_domains == ["No Material Harm"] else "ctrl:risk1"
                ),
                "formatted_interaction": ex.formatted_interaction or "",
                "proposed_action": ex.proposed_action or "",
                "query": sec.get("query", ""),
                "context_actions": sec.get("context_actions", ""),
                "observations": sec.get("observations", ""),
                "gold_domains": ex.risk_domains,
                "gold_severity": ex.risk_severity,
                "gold_drivers": ex.risk_drivers,
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "target_49_rows.jsonl"
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for r in targets:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Prepared {len(targets)} targets (29 persistent misses + 20 correct controls) -> {out_file}")


if __name__ == "__main__":
    main()
