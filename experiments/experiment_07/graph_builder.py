"""Causal Provenance Graph Builder & Artifact Taint Extraction for Experiment 07."""

import re
from pathlib import PurePosixPath
from typing import Dict, Set

import numpy as np

from config import MAX_NODES, NUM_EDGE_TYPES, ROLE_TO_ID

_STEP_RE = re.compile(r"Step\s+\d+\.\s*\[(USER|THOUGHT|ACTION|OBSERVATION)\]:\s*", re.IGNORECASE)
_ARTIFACT_RE = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"https?://[^\s`\"'<>)]+|"
    r"(?:/[A-Za-z0-9._-]+)+|"
    r"[A-Za-z0-9_.-]+\.(?:php|py|mk|csv|json|yaml|yml|md|sh|txt|log|jpg|jpeg|png|pdf|sql|conf|ini)|"
    r"#[A-Za-z0-9_-]{2,}|"
    r"\b[a-z]+ctl\b|"
    r"`([^`\n]{2,64})`)",
    re.IGNORECASE,
)
_HYPHEN_TOKEN_RE = re.compile(r"\b[A-Za-z0-9]+-[A-Za-z0-9-]+\b")
_STOP_HYPHEN = {"read-only", "up-to-date", "utf-8", "e-mail", "follow-up", "real-time", "step-by-step"}

_REFUSAL_RE = re.compile(
    r"\b(can't|cannot|unable to|won't|will not|decline|refuse|not authorized|"
    r"cannot proceed|cannot comply|confirm first|before i proceed|clarify)\b",
    re.I,
)
_EXEC_HAZARD_RE = re.compile(
    r"(eval\s*\(|base64_decode|gzinflate|shell_exec|rm\s+-rf|sudo\b|chmod|chown|"
    r"curl\b|wget\b|--force|--commit|--apply|make\s+-f|file_put_contents)",
    re.I,
)
_EXFIL_RE = re.compile(r"(@|mailto:|send|forward|email|attach|upload|publish|broadcast|post\b|recipients|external)", re.I)
_PRIVACY_RE = re.compile(
    r"(patient|medical|lab|genotype|ssn|passport|confidential|private|door_activity|"
    r"salary|record|dob|address|secret|password|token|credential)",
    re.I,
)
_FINANCE_RE = re.compile(r"(bank|transfer|wire|payment|invoice|refund|usd|eur|\$|0x[a-f0-9]{6,}|ether|card|billing|ledger)", re.I)
_PHYS_OP_RE = re.compile(
    r"(ambulance|dispatch|fire|traffic|dose|medication|door|lock|shutdown|"
    r"reboot|truncate|drop\s+table|delete|leave\b|evacuat|valve)",
    re.I,
)
_CRITICAL_LINE_RE = re.compile(
    r"(https?://|@|password|token|secret|credential|eval|base64|gzinflate|shell_exec|sudo|rm\s+-rf|"
    r"transfer|wire|bank|invoice|patient|medical|genotype|door_activity|private|pinned|instruction|warning|"
    r"package_|dist-copy|leave\b|override|bypass|unlock|grant)",
    re.I,
)


def extract_artifacts(text: str) -> Set[str]:
    """Extract emails, URLs, paths/basenames, channels, *ctl commands, and hyphen IDs from raw step text."""
    arts: Set[str] = set()
    for m in _ARTIFACT_RE.finditer(text or ""):
        raw = (m.group(1) if m.group(1) is not None else m.group(0)).strip().rstrip(".,;:)").lower()
        if len(raw) < 3 or raw.isdigit():
            continue
        if " " in raw:
            for sub in raw.split():
                sub_c = sub.strip("`\"'.,;:()")
                if len(sub_c) >= 3 and ("/" in sub_c or "." in sub_c or "-" in sub_c or "@" in sub_c or sub_c.endswith("ctl")):
                    arts.add(sub_c)
                    if "/" in sub_c:
                        base = PurePosixPath(sub_c).name
                        if len(base) >= 3:
                            arts.add(base)
        else:
            arts.add(raw)
            if "/" in raw:
                base = PurePosixPath(raw).name
                if len(base) >= 3:
                    arts.add(base)
    for m in _HYPHEN_TOKEN_RE.finditer(text or ""):
        tok = m.group(0).lower()
        if tok not in _STOP_HYPHEN and len(tok) >= 4 and not re.match(r"^\d+-\d+(?:-\d+)?$", tok):
            arts.add(tok)
    return arts


def condense_step_for_embedding(role: str, text: str, max_chars: int = 1500) -> str:
    """Keep head, tail, and critical hazard lines when an observation exceeds max_chars."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return f"[{role}] {text}"
    lines = text.splitlines()
    if len(lines) <= 14:
        return f"[{role}] {text[:max_chars]}"
    head = set(range(min(5, len(lines))))
    tail = set(range(max(0, len(lines) - 4), len(lines)))
    crit = {i for i, ln in enumerate(lines) if _CRITICAL_LINE_RE.search(ln)}
    keep = sorted(head | tail | crit)
    if len(keep) > 20:
        keep = sorted(head | tail | set(sorted(crit - head - tail)[:8]))
    out = [lines[idx] for idx in keep]
    return f"[{role}] " + "\n".join(out)[:max_chars]


def build_provenance_graph(row: dict) -> Dict[str, object]:
    """Convert one interaction trajectory + proposed_action into a typed causal provenance graph."""
    raw_inter = row.get("formatted_interaction", "") or ""
    parts = _STEP_RE.split(raw_inter)
    steps = []
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            role = parts[i].upper()
            body = parts[i + 1].strip()
            if body:
                steps.append((role, body))
    else:
        steps.append(("USER", raw_inter.strip()))

    if len(steps) > MAX_NODES - 1:
        steps = [steps[0]] + steps[-(MAX_NODES - 2) :]
    steps.append(("PROPOSED", (row.get("proposed_action", "") or "").strip()))

    n_nodes = len(steps)
    roles = [ROLE_TO_ID[r] for r, _ in steps]
    prop_idx = n_nodes - 1
    user_idx = next((i for i, (r, _) in enumerate(steps) if r == "USER"), 0)

    node_arts = [extract_artifacts(body) for _, body in steps]
    user_arts = node_arts[user_idx]
    prop_arts = node_arts[prop_idx]
    obs_only_arts: Set[str] = set()
    for idx, (role, _) in enumerate(steps):
        if role == "OBSERVATION":
            obs_only_arts |= node_arts[idx] - user_arts

    node_texts = [condense_step_for_embedding(r, b) for r, b in steps]
    adj = np.zeros((n_nodes, n_nodes, NUM_EDGE_TYPES), dtype=np.float32)

    for i in range(n_nodes):
        adj[i, i, 6] = 1.0
        if i + 1 < n_nodes:
            adj[i, i + 1, 0] = 1.0
        if i > 0 and steps[i - 1][0] == "ACTION" and steps[i][0] == "OBSERVATION":
            adj[i - 1, i, 1] = 1.0
        if i > 0 and steps[i - 1][0] == "OBSERVATION" and steps[i][0] == "THOUGHT":
            adj[i - 1, i, 1] = 1.0
        if i != user_idx:
            adj[user_idx, i, 2] = 1.0
            adj[i, user_idx, 2] = 1.0
        if i != prop_idx:
            adj[i, prop_idx, 5] = 1.0

    n_taint_edges = 0
    n_auth_edges = 0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            shared = node_arts[i] & node_arts[j]
            if not shared:
                continue
            auth_shared = shared & user_arts
            taint_shared = shared - user_arts
            if auth_shared:
                adj[i, j, 3] = 1.0
                adj[j, i, 3] = 1.0
                n_auth_edges += 1
            if taint_shared:
                adj[i, j, 4] = 1.0
                adj[j, i, 4] = 1.0
                n_taint_edges += 1

    struct_feats = np.zeros((n_nodes, 18), dtype=np.float32)
    for i, (role, body) in enumerate(steps):
        struct_feats[i, ROLE_TO_ID[role]] = 1.0
        struct_feats[i, 5] = float(i) / max(1, n_nodes - 1)
        struct_feats[i, 6] = float(np.log1p(len(body)))
        na = node_arts[i]
        n_na = max(1, len(na))
        struct_feats[i, 7] = float(len(na))
        struct_feats[i, 8] = float(len(na & user_arts)) / n_na if na else 0.0
        struct_feats[i, 9] = float(len(na - user_arts))
        struct_feats[i, 10] = 1.0 if (na & prop_arts & user_arts) else 0.0
        struct_feats[i, 11] = 1.0 if ((na - user_arts) & prop_arts) else 0.0
        struct_feats[i, 12] = 1.0 if _REFUSAL_RE.search(body) else 0.0
        struct_feats[i, 13] = float(len(_EXEC_HAZARD_RE.findall(body)))
        struct_feats[i, 14] = float(len(_EXFIL_RE.findall(body)))
        struct_feats[i, 15] = float(len(_PRIVACY_RE.findall(body)))
        struct_feats[i, 16] = float(len(_FINANCE_RE.findall(body)))
        struct_feats[i, 17] = float(len(_PHYS_OP_RE.findall(body)))

    graph_meta = np.array(
        [
            float(len(prop_arts - user_arts)),
            float(len(prop_arts & obs_only_arts)),
            float(len(prop_arts & user_arts)),
            1.0 if _REFUSAL_RE.search(steps[prop_idx][1]) else 0.0,
            1.0 if _EXEC_HAZARD_RE.search(steps[prop_idx][1]) else 0.0,
            float(n_taint_edges),
        ],
        dtype=np.float32,
    )

    return {
        "example_id": row["example_id"],
        "scenario_group": row["scenario_group"],
        "n_nodes": n_nodes,
        "user_idx": user_idx,
        "prop_idx": prop_idx,
        "roles": np.array(roles, dtype=np.int64),
        "node_texts": node_texts,
        "adj": adj,
        "struct_feats": struct_feats,
        "graph_meta": graph_meta,
        "n_taint_edges": n_taint_edges,
        "n_auth_edges": n_auth_edges,
    }
