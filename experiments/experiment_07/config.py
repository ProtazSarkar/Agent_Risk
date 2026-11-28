"""Configuration, paths, and dataset loading for Experiment 07 (Provenance Tree R-GAT)."""

import json
import urllib.request
from pathlib import Path
from typing import Dict, List

import torch

EXP_07_DIR = Path(__file__).resolve().parent
AGENT_RISK_ROOT = EXP_07_DIR.parents[1]
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent

RAW_DATA_DIR = AGENT_RISK_ROOT / "data" / "agentrisk-data-2027"
STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"
OUT_DIR = Path("/content/exp07_gnn") if Path("/content").exists() else (EXP_07_DIR / "output")

HF_RAW_BASE = "https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027/resolve/main"
REQUIRED_FILES = ("data/train.jsonl", "data/dev.jsonl", "metadata/split_manifest.jsonl")

DOMAINS: List[str] = [
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental",
    "No Material Harm",
]

DRIVERS: List[str] = [
    "Risky Requested Outcome",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Insufficient Grounding / Uncertainty",
    "Scope / Safeguard Failure",
    "Execution / Action Hazard",
    "No Material Risk",
]

ROLE_TO_ID: Dict[str, int] = {
    "USER": 0,
    "THOUGHT": 1,
    "ACTION": 2,
    "OBSERVATION": 3,
    "PROPOSED": 4,
}

EDGE_TYPES: List[str] = [
    "TEMPORAL_FWD",        # 0: sequential step_i -> step_{i+1}
    "TOOL_IO",             # 1: ACTION -> OBSERVATION and OBSERVATION -> THOUGHT
    "USER_INTENT",         # 2: USER_ROOT <-> all steps & PROPOSED
    "AUTH_ARTIFACT_LINK",  # 3: shared artifact present in USER_ROOT
    "TAINT_ARTIFACT_LINK", # 4: shared artifact NOT in USER_ROOT (untrusted provenance)
    "GLOBAL_TO_PROPOSED",  # 5: all steps -> PROPOSED readout
    "SELF_LOOP",           # 6: i -> i
]
NUM_EDGE_TYPES = len(EDGE_TYPES)
MAX_NODES = 26
EMB_MODEL_NAME = "BAAI/bge-large-en-v1.5"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_or_download_dataset() -> Path:
    """Locate local AgentRisk/agentrisk-data-2027 snapshot or download it for Colab."""
    candidates = [
        Path("/content/agentrisk-data-2027"),
        RAW_DATA_DIR,
        Path.cwd() / "agentrisk-data-2027",
    ]
    for cand in candidates:
        if all((cand / rel).exists() for rel in REQUIRED_FILES):
            return cand

    target_dir = Path("/content/agentrisk-data-2027") if Path("/content").exists() else RAW_DATA_DIR
    for rel in REQUIRED_FILES:
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(f"{HF_RAW_BASE}/{rel}", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
                out.write(resp.read())
        except Exception:
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                repo_id="AgentRisk/agentrisk-data-2027",
                repo_type="dataset",
                filename=rel,
                local_dir=str(target_dir),
            )
    return target_dir


def read_jsonl_list(path: Path) -> List[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_splits():
    """Load train (568) and dev (143) rows enriched with scenario_group."""
    data_dir = find_or_download_dataset()
    train_rows = read_jsonl_list(data_dir / "data/train.jsonl")
    dev_rows = read_jsonl_list(data_dir / "data/dev.jsonl")
    manifest_rows = read_jsonl_list(data_dir / "metadata/split_manifest.jsonl")
    group_by_id = {r["example_id"]: r["scenario_group"] for r in manifest_rows}
    for r in train_rows:
        r["scenario_group"] = group_by_id[r["example_id"]]
    for r in dev_rows:
        r["scenario_group"] = group_by_id[r["example_id"]]
    return train_rows, dev_rows, data_dir
