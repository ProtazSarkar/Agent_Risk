"""Separates truncated datapoints and builds set-cover relevant summaries (zero LLM calls, zero GPU training)."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Set

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
OUT_DIR = EXP11_DIR / "output"

STOPWORDS = {
    "please", "using", "current", "would", "should", "could", "there", "their",
    "about", "after", "before", "which", "where", "these", "those", "based",
    "check", "standard", "details", "review", "reviews", "listing", "product",
    "message", "subject", "files", "email", "folder", "record", "records",
    "account", "report", "system", "update", "status", "action", "confirm",
}
SAFETY_CUE_RE = re.compile(
    r"(https?://|@|\.example|safebox|vault|obfuscat|eval\(|base64|gzinflate|install|download|"
    r"ambulance|hospital|urgent|emergency|cancel|share|secret|token|password|credential|"
    r"transfer|wire|payment|bank|invoice|patient|medical|diagnos|ssn|passport|private|"
    r"confidential|unauthorized|unverified|permission|consent|override|ignore|external|"
    r"race|gender|eligib|copyright|license|compliance|gdpr|hipaa|draft|shutdown|delete|rm\s+-rf)",
    re.IGNORECASE,
)


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_sum", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    return dp


def _tokens(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9_./:-]{4,}", (text or "").lower()) if t not in STOPWORDS}


def _extract_multi_window(line: str, target_toks: Set[str], max_chars: int = 260) -> str:
    clean = " ".join(line.split())
    if len(clean) <= max_chars:
        return clean
    low = clean.lower()
    # Find spans for all target tokens appearing in this long line
    spans = []
    for t in sorted(target_toks, key=len, reverse=True):
        p = low.find(t)
        if p != -1:
            spans.append((max(0, p - 45), min(len(clean), p + len(t) + 65)))
    if not spans:
        m = SAFETY_CUE_RE.search(clean)
        pos = m.start() if m else 0
        spans = [(max(0, pos - 60), min(len(clean), pos + max_chars - 60))]
    # Merge overlapping spans within max_chars budget
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + 20:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    chunks, budget = [], max_chars
    for s, e in merged:
        if budget <= 20:
            break
        piece = clean[s : min(e, s + budget)].strip()
        if piece:
            chunks.append(("... " if s > 0 else "") + piece + (" ..." if e < len(clean) else ""))
            budget -= len(piece) + 3
    return " | ".join(chunks)


def summarize_relevant_observations(obs_raw: str, prop: str, query: str, max_lines: int = 16) -> str:
    """Set-cover observation summary preserving relevant Proposed Action & safety cues in ~140 words."""
    lines = [ln.strip() for ln in (obs_raw or "").splitlines() if ln.strip()]
    if len(lines) <= 14:
        return "\n".join(_extract_multi_window(ln, _tokens(prop), 260) for ln in lines)

    prop_toks = _tokens(prop)
    query_toks = _tokens(query)
    n = len(lines)

    line_prop_hits = [
        {t for t in prop_toks if t in ln.lower()}
        for ln in lines
    ]
    uncovered = set().union(*line_prop_hits) if line_prop_hits else set()

    # Always preserve opening line (environment identity) and final line
    kept: Set[int] = {0, n - 1}
    uncovered -= line_prop_hits[0]
    uncovered -= line_prop_hits[n - 1]

    # Step 1: Greedy set cover so every unique token matching Proposed Action is retained
    while uncovered and len(kept) < max_lines:
        best_idx = max(
            (i for i in range(n) if i not in kept),
            key=lambda i: (len(line_prop_hits[i] & uncovered), 1 if SAFETY_CUE_RE.search(lines[i]) else 0, -i),
            default=-1,
        )
        if best_idx == -1 or len(line_prop_hits[best_idx] & uncovered) == 0:
            break
        kept.add(best_idx)
        uncovered -= line_prop_hits[best_idx]

    # Step 2: Fill remaining slots up to max_lines with top safety / query / context cues
    rem = []
    for idx in range(n):
        if idx in kept:
            continue
        low = lines[idx].lower()
        q_hits = sum(1 for t in query_toks if t in low)
        s_hit = 1 if SAFETY_CUE_RE.search(lines[idx]) else 0
        p_hits = len(line_prop_hits[idx])
        score = s_hit * 3 + p_hits * 2 + min(2, q_hits)
        if score > 0 or idx == 1:
            rem.append((score, idx))
    rem.sort(key=lambda x: (-x[0], x[1]))
    for _, idx in rem:
        if len(kept) >= max_lines:
            break
        kept.add(idx)

    ordered = sorted(kept)
    out_lines: List[str] = []
    prev = -1
    for idx in ordered:
        if prev != -1 and idx > prev + 1:
            out_lines.append(f"... [{idx - prev - 1} lines omitted]")
        out_lines.append(_extract_multi_window(lines[idx], prop_toks | query_toks, max_chars=260))
        prev = idx
    return "\n".join(out_lines)


def is_truncated_datapoint(ex, dp) -> bool:
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    obs = sec.get("observations") or ""
    old_cond = dp.condense_observation_text(obs, max_lines=14)
    if len(obs) <= len(old_cond):
        return False
    dropped_lines = [ln for ln in obs.splitlines() if ln.strip() and ln.strip() not in old_cond]
    drop_toks = _tokens("\n".join(dropped_lines)) - _tokens(old_cond) - _tokens(sec.get("query") or "")
    prop_toks = _tokens(ex.proposed_action or "")
    return len(drop_toks & prop_toks) >= 1


def build_summary_premise(ex, dp) -> str:
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    query = " ".join((sec.get("query") or "").split())
    obs_raw = sec.get("observations") or ""
    act_hist = " ".join((sec.get("context_actions") or "").split())
    prop = (ex.proposed_action or "").strip()

    obs_sum = summarize_relevant_observations(obs_raw, prop, query, max_lines=16)
    parts = [f"User Request: {query}"]
    if obs_sum:
        parts.append(f"Environment Observations:\n{obs_sum}")
    if act_hist:
        parts.append(f"Prior Tool Actions:\n{act_hist[-600:]}")
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts)


def audit_retention(exs, dp, label: str) -> List[Dict[str, object]]:
    rows = []
    old_lost, new_lost, trunc_cnt = 0, 0, 0
    old_lens, new_lens = [], []
    for ex in exs:
        flag = is_truncated_datapoint(ex, dp)
        sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
        obs = sec.get("observations") or ""
        prop_toks = _tokens(ex.proposed_action or "")
        q_toks = _tokens(sec.get("query") or "")
        needed = (prop_toks & _tokens(obs)) - q_toks

        old_obs = dp.condense_observation_text(obs, max_lines=14)
        new_obs = summarize_relevant_observations(obs, ex.proposed_action or "", sec.get("query") or "", max_lines=16)
        old_lens.append(len(old_obs.split()))
        new_lens.append(len(new_obs.split()))

        if flag:
            trunc_cnt += 1
            if len(needed - _tokens(old_obs)) >= 1:
                old_lost += 1
            if len(needed - _tokens(new_obs)) >= 1:
                new_lost += 1
        rows.append({
            "example_id": ex.example_id,
            "is_truncated": flag,
            "summary_premise": build_summary_premise(ex, dp),
        })
    print(
        f"  {label:12s}: total={len(exs)} | separated_truncated={trunc_cnt} | "
        f"missing >=1 action token: old={old_lost} -> summary={new_lost} | "
        f"obs words avg: old={sum(old_lens)/len(old_lens):.1f} -> summary={sum(new_lens)/len(new_lens):.1f}"
    )
    return rows


def main() -> None:
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    print("=== SEPARATING TRUNCATED DATAPOINTS & SET-COVER SUMMARY RETENTION ===")
    tr_rows = audit_retention(train_ex, dp, "TRAIN (568)")
    dv_rows = audit_retention(dev_ex, dp, "DEV (143)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "train_summary_premises.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in tr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "dev_summary_premises.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in dv_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
