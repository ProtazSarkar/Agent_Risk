"""Experiment 16: Rate-Limit-Aware Groq Runner for the Dual-Domain Causal Consequence Checker."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from groq import Groq, RateLimitError

EXP16_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP16_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP16_DIR / "output"
CACHE_PATH = OUT_DIR / "causal_dual_cache.jsonl"

sys.path.insert(0, str(EXP16_DIR))
import causal_dual_checker as cdc  # noqa: E402


def _load_dp3():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_16r", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    return dp


def _parse_reset_seconds(val: str) -> float:
    m_s = re.search(r"(\d+(?:\.\d+)?)s", val or "")
    m_m = re.search(r"(\d+(?:\.\d+)?)m(?!s)", val or "")
    sec = (float(m_m.group(1)) * 60.0 if m_m else 0.0) + (float(m_s.group(1)) if m_s else 0.0)
    return max(2.0, sec)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["misses29", "dev143", "calib40"], default="dev143")
    args = parser.parse_args()

    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY missing")

    dp = _load_dp3()
    if args.target == "calib40":
        import numpy as np
        train_ex = dp.load_dataset_with_manifest("train")
        sig = np.load(BEST_DIR / "signals_cache.npz")
        examples = [train_ex[int(i)] for i in sig["calib_idx"]]
    elif args.target == "misses29":
        dev_ex = dp.load_dataset_with_manifest("dev")
        miss_ids = {json.loads(ln)["example_id"] for ln in open(EXP11_OUT / "persistent_misses_dev.jsonl", encoding="utf-8") if ln.strip()}
        examples = [ex for ex in dev_ex if ex.example_id in miss_ids]
    else:
        examples = dp.load_dataset_with_manifest("dev")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cached: Dict[str, dict] = {}
    if CACHE_PATH.exists():
        for ln in open(CACHE_PATH, encoding="utf-8"):
            if ln.strip():
                rec = json.loads(ln)
                cached[rec["example_id"]] = rec["causal_output"]

    missing = [ex for ex in examples if ex.example_id not in cached]
    print(f"Exp16 Dual-Domain Checker ({args.target}) | Total={len(examples)} | Cached={len(cached)} | Missing={len(missing)}", flush=True)
    if not missing:
        return

    client = Groq(api_key=api_key)
    models = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    m_idx = 0

    for k, ex in enumerate(missing, 1):
        msg = cdc.build_untruncated_user_message(ex.formatted_interaction or "", ex.proposed_action or "")
        ok = False
        used_model = None
        while m_idx < len(models) and not ok:
            model_id = models[m_idx]
            kwargs = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": cdc.DUAL_CAUSAL_SYSTEM_PROMPT},
                    {"role": "user", "content": msg},
                ],
                "temperature": 0.0,
                "max_tokens": 2400,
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
                    with open(CACHE_PATH, "a", encoding="utf-8", newline="\n") as f:
                        f.write(json.dumps({"example_id": ex.example_id, "causal_output": parsed}, ensure_ascii=False) + "\n")
                    ok = True
                    used_model = model_id
                    time.sleep(0.35)
                    break
                except RateLimitError as exc:
                    wait_s = _parse_reset_seconds(str(exc))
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
            raise RuntimeError(f"Failed on {ex.example_id}")
        if k % 10 == 0 or k == len(missing):
            print(f"  Queried {k}/{len(missing)} (latest={ex.example_id} via {used_model})", flush=True)


if __name__ == "__main__":
    main()
