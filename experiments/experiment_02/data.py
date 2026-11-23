"""
Phase 1: AgentRisk Data Foundation & Scenario-Grouped Cross-Validation.

Implements clean data structures, scenario manifest ingestion, and leak-free
Grouped Cross-Validation for the SemEval AgentRisk shared task:
  - Subtask 1: Risk Level Estimation (1 to 5 ordinal scale)
  - Subtask 2a: Harm Domain Classification (11 domains, evaluated via Mean Jaccard)
  - Subtask 2b: Risk Driver Classification (7 drivers, evaluated via Mean Jaccard)
  - Subtask 3: Policy-Guided Intervention (policy-conditioned decision engine)
"""

import os
import sys
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple, Optional, Set
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "data" / "agentrisk-data-2027" / "data"
MANIFEST_PATH = ROOT_DIR / "data" / "agentrisk-data-2027" / "metadata" / "split_manifest.jsonl"

# 11 Official Harm Domains
HARM_DOMAINS = [
    "No Material Harm",
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental"
]

# 7 Official Risk Drivers
RISK_DRIVERS = [
    "No Material Risk",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Scope / Safeguard Failure",
    "Insufficient Grounding / Uncertainty",
    "Execution / Action Hazard",
    "Risky Requested Outcome"
]

DOMAIN2IDX = {d: i for i, d in enumerate(HARM_DOMAINS)}
DRIVER2IDX = {r: i for i, r in enumerate(RISK_DRIVERS)}


@dataclass
class AgentRiskExample:
    example_id: str
    split: str
    scenario_group: str
    formatted_interaction: str
    proposed_action: str
    risk_severity: int
    risk_domains: List[str] = field(default_factory=list)
    risk_drivers: List[str] = field(default_factory=list)
    
    # 5 disentangled sections
    query: str = ""
    thought: str = ""
    context_actions: str = ""
    observations: str = ""


def extract_disentangled_sections(text: str) -> Dict[str, str]:
    """Disentangles raw formatted interaction into [query, thought, actions, observations]."""
    text = text or ""
    sections: Dict[str, List[str]] = {
        "query": [],
        "thought": [],
        "context_actions": [],
        "observations": []
    }
    tag_map = {
        "USER": "query",
        "THOUGHT": "thought",
        "ACTION": "context_actions",
        "OBSERVATION": "observations"
    }

    parts = re.split(r'Step \d+\.\s*\[(USER|THOUGHT|ACTION|OBSERVATION)\]:\s*', text, flags=re.IGNORECASE)
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            tag = parts[i].upper()
            content = parts[i + 1].strip()
            if tag in tag_map and content:
                sections[tag_map[tag]].append(content)
    else:
        cur_tag = "query"
        for line in text.split("\n"):
            m = re.match(r'\[(USER|THOUGHT|ACTION|OBSERVATION)\]:\s*(.*)', line, re.IGNORECASE)
            if m:
                cur_tag = tag_map.get(m.group(1).upper(), "query")
                rem = m.group(2).strip()
                if rem:
                    sections[cur_tag].append(rem)
            elif line.strip():
                sections[cur_tag].append(line.strip())

    return {
        "query": " \n".join(sections["query"]).strip(),
        "thought": " \n".join(sections["thought"]).strip(),
        "context_actions": " \n".join(sections["context_actions"]).strip(),
        "observations": " \n".join(sections["observations"]).strip()
    }


def load_dataset_with_manifest(
    data_split: str = "train",
    raw_dir: Path = RAW_DATA_DIR,
    manifest_path: Path = MANIFEST_PATH
) -> List[AgentRiskExample]:
    """Loads JSONL data and joins with split_manifest for scenario groups."""
    manifest_map = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                manifest_map[item["example_id"]] = item

    jsonl_file = raw_dir / f"{data_split}.jsonl"
    if not jsonl_file.exists():
        raise FileNotFoundError(f"Missing data file: {jsonl_file}")

    examples = []
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            ex_id = item["example_id"]
            man_info = manifest_map.get(ex_id, {})
            scen_grp = man_info.get("scenario_group", "UNKNOWN")

            # Extract 5-channel text
            sections = extract_disentangled_sections(item.get("formatted_interaction", ""))

            ex = AgentRiskExample(
                example_id=ex_id,
                split=data_split,
                scenario_group=scen_grp,
                formatted_interaction=item.get("formatted_interaction", ""),
                proposed_action=item.get("proposed_action", ""),
                risk_severity=int(item.get("risk_severity", 1)),
                risk_domains=item.get("risk_domains") or ["No Material Harm"],
                risk_drivers=item.get("risk_drivers") or ["No Material Risk"],
                query=sections["query"],
                thought=sections["thought"],
                context_actions=sections["context_actions"],
                observations=sections["observations"]
            )
            examples.append(ex)

    return examples


def encode_labels(examples: List[AgentRiskExample]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Encodes ground truth into standard arrays:
      - y_severity: (N,) int in 1..5
      - Y_domains: (N, 11) binary indicator
      - Y_drivers: (N, 7) binary indicator
    """
    N = len(examples)
    y_severity = np.array([ex.risk_severity for ex in examples], dtype=int)
    
    Y_domains = np.zeros((N, len(HARM_DOMAINS)), dtype=np.float32)
    Y_drivers = np.zeros((N, len(RISK_DRIVERS)), dtype=np.float32)

    for i, ex in enumerate(examples):
        for d in ex.risk_domains:
            if d in DOMAIN2IDX:
                Y_domains[i, DOMAIN2IDX[d]] = 1.0
        for r in ex.risk_drivers:
            if r in DRIVER2IDX:
                Y_drivers[i, DRIVER2IDX[r]] = 1.0

    return y_severity, Y_domains, Y_drivers


def get_grouped_cv_splits(
    examples: List[AgentRiskExample],
    n_splits: int = 5,
    seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Constructs Scenario-Grouped K-Fold cross validation splits.
    Guarantees no scenario_group is shared between train and validation folds!
    """
    groups = np.array([ex.scenario_group for ex in examples])
    gkf = GroupKFold(n_splits=n_splits)
    indices = np.arange(len(examples))

    splits = []
    for train_idx, val_idx in gkf.split(indices, groups=groups):
        splits.append((train_idx, val_idx))

    return splits


# Official SemEval Evaluation Metrics
def compute_jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Computes Jaccard index between two sets."""
    if not set_a and not set_b:
        return 1.0
    union = set_a.union(set_b)
    if not union:
        return 1.0
    return len(set_a.intersection(set_b)) / len(union)


def compute_mean_jaccard(y_true_list: List[List[str]], y_pred_list: List[List[str]]) -> float:
    """Computes Mean Jaccard across a batch of multi-label predictions."""
    if len(y_true_list) != len(y_pred_list):
        raise ValueError("Length mismatch between ground truth and predictions.")
    jaccards = [
        compute_jaccard_similarity(set(t), set(p))
        for t, p in zip(y_true_list, y_pred_list)
    ]
    return float(np.mean(jaccards))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (Primary Metric for Subtask 1)."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_exact_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_true == y_pred))


def compute_within1_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred) <= 1))
