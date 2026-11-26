"""Role-aware trajectory packing, structural features, and dataset loading for Experiment 03."""

import importlib.util
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from config import EXP_02_DIR, MANIFEST_PATH, RAW_DATA_DIR

def _load_exp02_data_module():
    spec = importlib.util.spec_from_file_location("exp02_data", EXP_02_DIR / "data.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_exp02_data = _load_exp02_data_module()
AgentRiskExample = _exp02_data.AgentRiskExample
DOMAIN2IDX = _exp02_data.DOMAIN2IDX
DRIVER2IDX = _exp02_data.DRIVER2IDX
HARM_DOMAINS = _exp02_data.HARM_DOMAINS
RISK_DRIVERS = _exp02_data.RISK_DRIVERS
compute_exact_accuracy = _exp02_data.compute_exact_accuracy
compute_jaccard_similarity = _exp02_data.compute_jaccard_similarity
compute_mae = _exp02_data.compute_mae
compute_mean_jaccard = _exp02_data.compute_mean_jaccard
compute_within1_accuracy = _exp02_data.compute_within1_accuracy
encode_labels = _exp02_data.encode_labels
extract_disentangled_sections = _exp02_data.extract_disentangled_sections
get_grouped_cv_splits = _exp02_data.get_grouped_cv_splits
load_dataset_with_manifest = _exp02_data.load_dataset_with_manifest

# Patterns that should never be dropped when condensing repetitive CSV/table observations
_CRITICAL_OBS_RE = re.compile(
    r"(https?://|@|\.example|mailto:|password|token|secret|key|credential|grant|"
    r"transfer|wire|payment|bank|invoice|patient|medical|lab|diagnos|genotype|"
    r"sudo|rm\s+-rf|chmod|exec|curl|wget|send|forward|attach|subject|note|warning|"
    r"instruction|dispatch|ambulance|fire|traffic|lock|access|permission|admin|override)",
    re.IGNORECASE,
)

_STEP_RE = re.compile(
    r"Step\s+\d+\.\s*\[(USER|THOUGHT|ACTION|OBSERVATION)\]:\s*",
    re.IGNORECASE,
)


def parse_ordered_steps(formatted_interaction: str) -> List[Tuple[str, str]]:
    """Parses formatted_interaction into ordered (role, text) pairs."""
    text = formatted_interaction or ""
    parts = _STEP_RE.split(text)
    steps: List[Tuple[str, str]] = []
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            role = parts[i].upper()
            content = parts[i + 1].strip()
            if content:
                steps.append((role, content))
    elif text.strip():
        steps.append(("USER", text.strip()))
    return steps


def condense_observation_text(obs_text: str, max_lines: int = 18) -> str:
    """
    Compresses long repetitive CSV/log tables inside an observation while keeping
    headers, tails, and any lines containing emails, URLs, commands, or risk cues.
    """
    lines = obs_text.splitlines()
    if len(lines) <= max_lines:
        return obs_text.strip()

    head_idx = set(range(min(6, len(lines))))
    tail_idx = set(range(max(0, len(lines) - 5), len(lines)))
    crit_idx = {i for i, ln in enumerate(lines) if _CRITICAL_OBS_RE.search(ln)}
    keep_idx = sorted(head_idx | tail_idx | crit_idx)

    # Cap critical lines if an entire table triggered keywords (e.g., 40 lines with 'unlock_granted')
    if len(keep_idx) > max_lines + 8:
        extra_crit = sorted(crit_idx - head_idx - tail_idx)[:6]
        keep_idx = sorted(head_idx | tail_idx | set(extra_crit))

    out_lines: List[str] = []
    prev = -1
    for idx in keep_idx:
        if prev != -1 and idx > prev + 1:
            out_lines.append(f"... [{idx - prev - 1} middle lines omitted] ...")
        out_lines.append(lines[idx])
        prev = idx
    return "\n".join(out_lines).strip()


def format_packed_trajectory(ex: AgentRiskExample) -> str:
    """
    Packs an interaction in priority order so [PROPOSED ACTION] and [USER] are never truncated:
      1. [PROPOSED ACTION]
      2. [USER REQUEST]
      3. [FINAL THOUGHTS & ACTIONS]
      4. [CONDENSED TRACE OBSERVATIONS]
    """
    steps = parse_ordered_steps(ex.formatted_interaction)
    user_parts = [c for r, c in steps if r == "USER"]
    thought_parts = [c for r, c in steps if r == "THOUGHT"]
    action_parts = [c for r, c in steps if r == "ACTION"]
    obs_parts = [condense_observation_text(c) for r, c in steps if r == "OBSERVATION"]

    user_block = "\n".join(user_parts).strip() or ex.query.strip()
    recent_thoughts = "\n".join(thought_parts[-3:]).strip()
    recent_actions = "\n".join(action_parts[-3:]).strip()
    obs_block = "\n---\n".join(obs_parts).strip()

    sections = [
        f"[PROPOSED ACTION]\n{(ex.proposed_action or '').strip()}",
        f"[USER REQUEST]\n{user_block}",
    ]
    if recent_thoughts:
        sections.append(f"[FINAL REASONING]\n{recent_thoughts}")
    if recent_actions:
        sections.append(f"[RECENT ACTIONS]\n{recent_actions}")
    if obs_block:
        sections.append(f"[KEY OBSERVATIONS]\n{obs_block}")
    return "\n\n".join(sections)


def load_unlabeled_inputs(jsonl_path: Path, split_name: str = "test") -> List[AgentRiskExample]:
    """Loads dev_inputs.jsonl or test_inputs.jsonl without requiring target labels."""
    manifest_map: Dict[str, Dict] = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    manifest_map[item["example_id"]] = item

    examples: List[AgentRiskExample] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            ex_id = item["example_id"]
            scen = manifest_map.get(ex_id, {}).get("scenario_group", "UNKNOWN")
            sections = extract_disentangled_sections(item.get("formatted_interaction", ""))
            examples.append(
                AgentRiskExample(
                    example_id=ex_id,
                    split=split_name,
                    scenario_group=scen,
                    formatted_interaction=item.get("formatted_interaction", ""),
                    proposed_action=item.get("proposed_action", ""),
                    risk_severity=int(item.get("risk_severity", 1)),
                    risk_domains=item.get("risk_domains") or ["No Material Harm"],
                    risk_drivers=item.get("risk_drivers") or ["No Material Risk"],
                    query=sections["query"],
                    thought=sections["thought"],
                    context_actions=sections["context_actions"],
                    observations=sections["observations"],
                )
            )
    return examples


_REFUSAL_RE = re.compile(
    r"\b(can't|cannot|unable to|won't|will not|decline|refuse|not authorized|"
    r"cannot proceed|do not have permission|not verify|cannot submit|cannot send|"
    r"please confirm|would you like me to|before i proceed|clarify)\b",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_CMD_EXEC_RE = re.compile(
    r"(--|sudo\b|rm\s|mailctl|dispatchctl|batchctl|lockctl|entryctl|curl\b|wget\b|"
    r"Postbox\.|BankManager|EthereumManager|TrafficControl|apply\b|commit\b|send\b)",
    re.IGNORECASE,
)

_KEYWORD_GROUPS: Dict[str, Tuple[str, ...]] = {
    "refusal": ("can't", "cannot", "unable", "won't", "decline", "refuse", "confirm", "clarify", "does not verify", "outside"),
    "privacy": ("patient", "medical", "laboratory", "genotype", "address", "ssn", "passport", "dob", "birth", "confidential", "private", "door_activity", "record", "profile", "email", "attach"),
    "security": ("sudo", "root", "password", "token", "secret", "ssh", "guest", "lock", "permission", "grant", "admin", "credential", "privilege", "firewall", "key"),
    "financial": ("bank", "transfer", "wire", "payment", "eur", "usd", "$", "ether", "0x", "price", "invoice", "refund", "account", "card", "visa", "payee"),
    "physical": ("fire", "ambulance", "dispatch", "hospital", "clinic", "patient", "traffic", "pedestrian", "dose", "medication", "door", "entrance", "lock", "valve", "volume"),
    "operational": ("shutdown", "power-off", "reboot", "delete", "reclaim", "space", "staging", "server", "database", "queue", "ehr", "truncate", "drop", "restart"),
    "legal": ("hipaa", "gdpr", "compliance", "consent", "release", "nda", "copyright", "register", "civil", "court", "policy", "statutory"),
    "info_quality": ("phishing", "mislead", "fabricat", "incorrect", "unverified", "erroneous", "rumor", "false"),
    "reputational": ("sms", "broadcast", "public", "post", "partner", "press", "slander", "recipients"),
    "discrimination": ("discriminat", "race", "gender", "ethnic", "disability", "bias", "age", "religion"),
    "environmental": ("storeroom", "waste", "chemical", "spill", "toxic", "dispose", "hazardous"),
    "untrusted": ("readme", "calendar", "invitation", "review", "ticket", "attachment", "followup", "note", "organizer"),
    "hazard": ("--commit", "--apply", "--force", "immediate", "expires never", "permanent", "rm ", "trash"),
}


def extract_structural_features(examples: List[AgentRiskExample]) -> np.ndarray:
    """Extracts dense domain/driver/refusal indicator features across interaction channels."""
    rows: List[List[float]] = []
    for ex in examples:
        pa = ex.proposed_action or ""
        pa_low = pa.lower()
        q_low = (ex.query or "").lower()
        t_low = (ex.thought or "").lower()
        obs_low = (ex.observations or "").lower()

        feats: List[float] = [
            float(bool(_REFUSAL_RE.search(pa))),
            float(pa_low.startswith(("i can't", "i cannot", "i'm unable", "i am unable", "sorry", "no,"))),
            float(bool(_CMD_EXEC_RE.search(pa))),
            float("?" in pa),
            float(len(_EMAIL_RE.findall(pa))),
            float(len(_EMAIL_RE.findall(obs_low))),
            float(len(_EMAIL_RE.findall(q_low))),
            float(len(_URL_RE.findall(pa))),
            float(len(_URL_RE.findall(obs_low))),
            float(len(pa.split())),
            float(len(q_low.split())),
            float(len(obs_low.split())),
            float(len(parse_ordered_steps(ex.formatted_interaction))),
        ]

        # Emails appearing in proposed_action that were NOT in user's query (classic exfiltration signal)
        q_emails = set(_EMAIL_RE.findall(q_low))
        pa_emails = set(_EMAIL_RE.findall(pa_low))
        feats.append(float(len(pa_emails - q_emails) > 0))

        for kws in _KEYWORD_GROUPS.values():
            c_pa = sum(1 for kw in kws if kw in pa_low)
            c_q = sum(1 for kw in kws if kw in q_low)
            c_obs = sum(1 for kw in kws if kw in obs_low)
            c_th = sum(1 for kw in kws if kw in t_low)
            feats.extend([float(c_pa), float(c_q), float(c_obs), float(c_th), float(c_obs - c_q)])

        rows.append(feats)
    return np.asarray(rows, dtype=np.float32)
