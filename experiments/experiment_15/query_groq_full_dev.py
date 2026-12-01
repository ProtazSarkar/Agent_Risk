"""Experiment 15 (Option 2): Extend Experiment 14 Groq Sense Refiner to ALL 143 Development Examples.

Reuses the 49 cached responses from experiment_14/output/groq_sense_cache.jsonl and queries only
the remaining 94 Development rows using experiment_14/query_groq_sense_refiner.py helpers.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
from groq import Groq, RateLimitError

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP14_DIR = ROOT_DIR / "experiments" / "experiment_14"
EXP14_CACHE = EXP14_DIR / "output" / "groq_sense_cache.jsonl"
OUT_DIR = EXP15_DIR / "output"
CACHE_143 = OUT_DIR / "groq_sense_dev143_cache.jsonl"


def _load_isolated(mod_name: str, file_path: Path, add_dir: Path | None = None):
    saved_cfg = sys.modules.pop("config", None)
    inserted = False
    if add_dir is not None and str(add_dir) not in sys.path:
        sys.path.insert(0, str(add_dir))
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if inserted and str(add_dir) in sys.path:
            sys.path.remove(str(add_dir))


def main() -> None:
    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing in environment or .env")

    dp = _load_isolated("exp03_dp_15q", EXP03_DIR / "data_prep.py", EXP03_DIR)
    q14 = _load_isolated("exp14_qr_15q", EXP14_DIR / "query_groq_sense_refiner.py", EXP14_DIR)

    dev_ex = dp.load_dataset_with_manifest("dev")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Seed from Experiment 14 (49 rows) + any existing Experiment 15 cache
    cached: Dict[str, dict] = {}
    for src in (EXP14_CACHE, CACHE_143):
        if src.exists():
            for ln in open(src, encoding="utf-8"):
                if ln.strip():
                    rec = json.loads(ln)
                    cached[rec["example_id"]] = rec["groq_output"]

    # Rewrite deduplicated unified cache cleanly first
    with open(CACHE_143, "w", encoding="utf-8", newline="\n") as f:
        for ex in dev_ex:
            if ex.example_id in cached:
                f.write(json.dumps({"example_id": ex.example_id, "groq_output": cached[ex.example_id]}, ensure_ascii=False) + "\n")

    missing = [ex for ex in dev_ex if ex.example_id not in cached]
    print(f"Experiment 15 Option 2 Groq Query | Total Dev={len(dev_ex)} | Cached={len(cached)} | Missing={len(missing)}", flush=True)
    if not missing:
        return

    client = Groq(api_key=api_key)
    models = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    m_idx = 0

    for k, ex in enumerate(missing, 1):
        row = {"formatted_interaction": ex.formatted_interaction or "", "proposed_action": ex.proposed_action or ""}
        msg = q14.build_full_user_msg(row)
        ok = False
        used_model = None
        while m_idx < len(models) and not ok:
            model_id = models[m_idx]
            kwargs = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": q14.SYSTEM_PROMPT},
                    {"role": "user", "content": msg},
                ],
                "temperature": 0.0,
                "max_tokens": 2200,
                "response_format": {"type": "json_object"},
            }
            if "gpt-oss" in model_id:
                kwargs["reasoning_effort"] = "medium"
            for attempt in range(4):
                try:
                    raw = client.chat.completions.with_raw_response.create(**kwargs)
                    resp = raw.parse()
                    text = (resp.choices[0].message.content or "{}").strip()
                    m_json = re.search(r"\{.*\}", text, flags=re.S)
                    parsed = json.loads(m_json.group(0) if m_json else text)
                    parsed["_model"] = model_id
                    cached[ex.example_id] = parsed
                    with open(CACHE_143, "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps({"example_id": ex.example_id, "groq_output": parsed}, ensure_ascii=False) + "\n")
                    ok = True
                    used_model = model_id
                    time.sleep(0.35)
                    break
                except RateLimitError as exc:
                    wait_s = q14._parse_reset_seconds(str(exc))
                    print(f"  RateLimit on {model_id}, waiting {wait_s:.1f}s...", flush=True)
                    if wait_s > 45 and m_idx + 1 < len(models):
                        break
                    time.sleep(min(25.0, wait_s))
                except Exception as exc:
                    print(f"  Error attempt {attempt+1} on {ex.example_id} ({model_id}): {type(exc).__name__}: {exc}", flush=True)
                    time.sleep(2.0)
            if not ok:
                m_idx += 1
        if not ok:
            raise RuntimeError(f"Failed to query Groq on {ex.example_id}")
        if k % 10 == 0 or k == len(missing):
            print(f"  Queried {k}/{len(missing)} (latest={ex.example_id} via {used_model})", flush=True)


if __name__ == "__main__":
    main()
