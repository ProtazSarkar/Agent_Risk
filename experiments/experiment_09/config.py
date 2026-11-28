"""Configuration, hardware guardrails (6 GB RTX 3050 safe), and fold-aligned loaders for Experiment 09."""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

EXP_09_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = EXP_09_DIR.parent
EXP_03_DIR = EXPERIMENTS_DIR / "experiment_03"
EXP_07_DIR = EXPERIMENTS_DIR / "experiment_07"
AGENT_RISK_ROOT = EXPERIMENTS_DIR.parent
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent
STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"

MODELS_DIR = EXP_09_DIR / "models"
OUTPUT_DIR = EXP_09_DIR / "output"

# Exact exp03 label vocabulary order (index 0 = No Material Harm / No Material Risk)
HARM_DOMAINS: List[str] = [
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
    "Environmental",
]

RISK_DRIVERS: List[str] = [
    "No Material Risk",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Scope / Safeguard Failure",
    "Insufficient Grounding / Uncertainty",
    "Execution / Action Hazard",
    "Risky Requested Outcome",
]

ROLE_TO_ID: Dict[str, int] = {
    "USER": 0,
    "THOUGHT": 1,
    "ACTION": 2,
    "OBSERVATION": 3,
    "PROPOSED": 4,
}

NUM_EDGE_TYPES = 7
MAX_NODES = 26
MODEL_NAME = "answerdotai/ModernBERT-base"


def configure_cuda_env() -> None:
    """Apply allocator and tokenizer settings suited for 6 GB Windows GPUs."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if torch.cuda.is_available():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig09:
    model_name: str = MODEL_NAME
    max_length: int = 1536
    batch_size: int = 2
    grad_accum: int = 4
    eval_batch_size: int = 2
    phase1_epochs: int = 5
    phase2_epochs: int = 6
    unfreeze_top_layers: int = 6
    lr_gnn_p1: float = 5e-4
    lr_gnn_p2: float = 2e-4
    lr_bert_p2: float = 1.5e-5
    weight_decay: float = 0.015
    d_model: int = 256
    seed: int = 42


def get_amp_config() -> Tuple[torch.device, torch.dtype, bool]:
    if torch.cuda.is_available():
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return torch.device("cuda"), (torch.bfloat16 if bf16_ok else torch.float16), (not bf16_ok)
    return torch.device("cpu"), torch.float32, False


def _run_in_module_dir(mod_dir: Path, colliding: Tuple[str, ...], fn):
    saved = {k: sys.modules.pop(k) for k in colliding if k in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, str(mod_dir))
    try:
        return fn()
    finally:
        for k in colliding:
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        sys.path[:] = saved_path


def load_exp03_aligned_splits():
    """Load exact train/dev rows and 5-fold GroupKFold splits matching exp03 checkpoints."""
    def _inner():
        import data_prep as dp3
        train_ex = dp3.load_dataset_with_manifest("train")
        dev_ex = dp3.load_dataset_with_manifest("dev")
        splits = dp3.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
        y_sev, Y_dom, Y_drv = dp3.encode_labels(train_ex)
        train_dicts = [
            {
                "example_id": e.example_id,
                "scenario_group": e.scenario_group,
                "formatted_interaction": e.formatted_interaction,
                "proposed_action": e.proposed_action,
                "risk_severity": e.risk_severity,
                "risk_domains": list(e.risk_domains),
                "risk_drivers": list(e.risk_drivers),
            }
            for e in train_ex
        ]
        dev_dicts = [
            {
                "example_id": e.example_id,
                "scenario_group": e.scenario_group,
                "formatted_interaction": e.formatted_interaction,
                "proposed_action": e.proposed_action,
                "risk_severity": e.risk_severity,
                "risk_domains": list(e.risk_domains),
                "risk_drivers": list(e.risk_drivers),
            }
            for e in dev_ex
        ]
        return train_dicts, dev_dicts, splits, y_sev, Y_dom, Y_drv

    return _run_in_module_dir(EXP_03_DIR, ("config", "data_prep"), _inner)


def build_provenance_graphs(rows: List[dict]) -> List[dict]:
    """Reuse Experiment 07 causal provenance graph builder."""
    def _inner():
        import graph_builder as gb7
        return [gb7.build_provenance_graph(r) for r in rows]

    return _run_in_module_dir(EXP_07_DIR, ("config", "graph_builder"), _inner)
