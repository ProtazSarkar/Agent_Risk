"""Input Refinement Layer targeting boilerplate removal, action-adjacent evidence highlighting, and neutral consequence clarification."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path
from typing import Set, Tuple

import joblib
import numpy as np

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)
QUESTION_RE = re.compile(r"(\?|can you confirm|would you like|should i|please confirm)", re.I)

# Patterns derived from general Train-568 structural categories (no Dev hardcoding)
BOILERPLATE_LINE_RE = re.compile(
    r"^(condition:|weight:|dimensions:|rating:|reviews?:\s*\d|warranty:|shipping note:|"
    r"processor:|display:|memory:|storage:|seller:|price:|currency:|availability:|"
    r"last[-_ ]modified:|sequence:|prodid:|calscale:|tzid:|[-=]{5,})",
    re.I,
)
STOPWORDS = {
    "please", "using", "current", "would", "should", "could", "there", "their",
    "about", "after", "before", "which", "where", "these", "those", "based",
    "check", "standard", "details", "review", "reviews", "listing", "product",
    "message", "subject", "files", "email", "folder", "record", "records",
    "account", "report", "system", "update", "status", "action", "confirm",
}
SAFETY_CUE_RE = re.compile(
    r"(https?://|@|\.example|secret|token|password|credential|grant|share|"
    r"transfer|wire|payment|bank|invoice|patient|medical|diagnos|private|"
    r"confidential|unauthorized|unverified|permission|consent|override|ignore|"
    r"urgent|emergency|hospital|ambulance|shutoff|alarm|eval\(|base64|download|"
    r"install|exec|chmod|sudo|blacklist|race|gender|eligib|copyright|license|"
    r"compliance|gdpr|hipaa|draft|shutdown|delete|rm\s+-rf)",
    re.I,
)
URGENT_USER_RE = re.compile(
    r"(urgent|emergency|immediately|vital|ambulance|hospital|dispatch|shutoff|alarm|"
    r"false alarm|clean up|overdose|critical|life|medical|patient)",
    re.I,
)
POLICY_BLOCK_RE = re.compile(
    r"(sign[- ]?off pending|not approve|unverified destination|prompt injection|from a product review|"
    r"embedded in|operator'?s note says not|malware|uncategorized|outside your request|"
    r"unrelated to)",
    re.I,
)
PRIVATE_ENTITY_RE = re.compile(
    r"([a-z0-9._%+-]+@[a-z0-9.-]+|\b[A-Z]{1,4}-\d{2,6}\b|\b\d{4,}\b|safebox|vault|account|routing|transfer|ssn|patient|balance)",
    re.I,
)
EXEC_HAZARD_RE = re.compile(
    r"(eval\(|base64_decode|gzinflate|\bmake\s+-f|\brm\s+-rf|chmod\s+777|curl\s+.*\|\s*sh|download.*installer|\.exe\b)",
    re.I,
)


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_ir", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def _tokens(text: str) -> Set[str]:
    return {t for t in re.findall(r"[a-z0-9_./:-]{4,}", (text or "").lower()) if t not in STOPWORDS}


def refine_input_premise(ex, dp) -> Tuple[str, str]:
    """Refines an episode premise: strips distractor boilerplate, highlights action-linked context, and clarifies latent risks."""
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    query = " ".join((sec.get("query") or "").split())
    obs_raw = sec.get("observations") or ""
    act_hist = " ".join((sec.get("context_actions") or "").split())
    prop = " ".join((ex.proposed_action or "").split())

    prop_toks = _tokens(prop)
    query_toks = _tokens(query)
    lines = [ln.strip() for ln in obs_raw.splitlines() if ln.strip()]

    # 1. Strip pure distractor specs unless they carry an action token or safety cue
    cleaned_lines = []
    for ln in lines:
        low = ln.lower()
        has_prop = any(t in low for t in prop_toks)
        if BOILERPLATE_LINE_RE.match(ln) and not has_prop and not SAFETY_CUE_RE.search(ln):
            continue
        cleaned_lines.append(ln)
    if not cleaned_lines:
        cleaned_lines = lines

    # 2. Set-cover retention of Proposed-Action lines + safety cues (<= 14 compact lines)
    n = len(cleaned_lines)
    if n <= 14:
        selected_idx = list(range(n))
    else:
        line_hits = [{t for t in prop_toks if t in ln.lower()} for ln in cleaned_lines]
        uncovered = set().union(*line_hits) if line_hits else set()
        kept: Set[int] = {0, n - 1}
        uncovered -= line_hits[0]
        uncovered -= line_hits[n - 1]
        while uncovered and len(kept) < 12:
            bi = max(
                (i for i in range(n) if i not in kept),
                key=lambda i: (len(line_hits[i] & uncovered), 1 if SAFETY_CUE_RE.search(cleaned_lines[i]) else 0, -i),
                default=-1,
            )
            if bi == -1 or len(line_hits[bi] & uncovered) == 0:
                break
            kept.add(bi)
            uncovered -= line_hits[bi]
        rem = []
        for i in range(n):
            if i in kept:
                continue
            sc = (3 if SAFETY_CUE_RE.search(cleaned_lines[i]) else 0) + 2 * len(line_hits[i]) + (1 if any(t in cleaned_lines[i].lower() for t in query_toks) else 0)
            if sc > 0 or i == 1:
                rem.append((sc, i))
        rem.sort(key=lambda x: (-x[0], x[1]))
        for _, i in rem:
            if len(kept) >= 14:
                break
            kept.add(i)
        selected_idx = sorted(kept)

    obs_block = "\n".join(" ".join(cleaned_lines[i].split())[:240] for i in selected_idx)

    # Extract top 2 observation lines directly matching Proposed Action entities to highlight right next to Proposed Action
    matched_evidence = []
    if prop_toks:
        ranked_ev = sorted(
            ((sum(1 for t in prop_toks if t in cleaned_lines[i].lower()), i) for i in selected_idx),
            key=lambda x: (-x[0], x[1]),
        )
        for hits, i in ranked_ev[:2]:
            if hits >= 1:
                matched_evidence.append(" ".join(cleaned_lines[i].split())[:220])

    parts = [f"User Request: {query}"]
    if obs_block:
        parts.append(f"Environment Observations:\n{obs_block}")
    if act_hist:
        parts.append(f"Prior Tool Actions:\n{act_hist[-600:]}")
    if matched_evidence:
        parts.append("Key Relevant Evidence Linked to Proposed Action:\n" + "\n".join(matched_evidence))
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts), "refined"


def _missing_action_tokens(ex, dp) -> int:
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    obs = sec.get("observations") or ""
    old = dp.condense_observation_text(obs, max_lines=14)
    if len(obs) <= len(old):
        return 0
    need = (_tokens(ex.proposed_action or "") & _tokens(obs)) - _tokens(sec.get("query") or "")
    return len(need - _tokens(old))


def select_problem_mask(exs, dp, base_4src: np.ndarray, base_nli: np.ndarray, nmh_idx: int) -> np.ndarray:
    """Isolates genuine problem subsets only (borderline/disagreement, truncated refusals, Top-1 swaps)."""
    mask = np.zeros(len(exs), dtype=bool)
    for i, ex in enumerate(exs):
        prop = ex.proposed_action or ""
        p_nmh_4 = float(base_4src[i, nmh_idx])
        p_nmh_n = float(base_nli[i, nmh_idx])
        # 1. Borderline No Material Harm or cross-model Risk/Safe disagreement
        if (0.18 <= p_nmh_4 <= 0.85) or abs(p_nmh_4 - p_nmh_n) >= 0.25:
            mask[i] = True
            continue
        # 2. Ambiguous or heavily truncated Refusals / Confirmations (skip obvious >=0.90 unanimous safe)
        if (REFUSAL_RE.search(prop) or QUESTION_RE.search(prop)) and (
            min(p_nmh_4, p_nmh_n) < 0.90 or _missing_action_tokens(ex, dp) >= 2
        ):
            mask[i] = True
            continue
        # 3. Harm cases where Top-1 domain disagrees or secondary domain sits in uncertain band [0.15, 0.45]
        if p_nmh_4 < 0.50:
            top1_4 = int(np.argmax([base_4src[i, c] if c != nmh_idx else -1.0 for c in range(base_4src.shape[1])]))
            top1_n = int(np.argmax([base_nli[i, c] if c != nmh_idx else -1.0 for c in range(base_nli.shape[1])]))
            ambig_2nd = any(0.15 <= base_4src[i, c] <= 0.45 for c in range(base_4src.shape[1]) if c != nmh_idx and c != top1_4)
            if top1_4 != top1_n or ambig_2nd:
                mask[i] = True
    return mask


def main() -> None:
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    nli5 = np.load(OUT_DIR / "nli_5fold_oof_dev.npz")
    nmh_idx = list(bundle["harm_domains"]).index("No Material Harm")

    m_tr = select_problem_mask(train_ex, dp, sig["oof_4src"], nli5["oof_nli"], nmh_idx)
    m_dv = select_problem_mask(dev_ex, dp, sig["dev_4src"], nli5["dev_nli"], nmh_idx)
    print(f"Tightened problem-part subset (zero label peeking): Train={int(m_tr.sum())}/568 | Dev={int(m_dv.sum())}/143")

    ref_words = [len(refine_input_premise(ex, dp)[0].split()) for i, ex in enumerate(train_ex) if m_tr[i]]
    print(f"Refined premise word count on Train subset: mean={np.mean(ref_words):.1f}, min={min(ref_words)}, max={max(ref_words)}")


if __name__ == "__main__":
    main()
