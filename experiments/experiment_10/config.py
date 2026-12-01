"""Configuration, official-aligned label descriptions, and data loaders for Experiment 10."""

from __future__ import annotations

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

EXP_10_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = EXP_10_DIR.parent
EXP_03_DIR = EXPERIMENTS_DIR / "experiment_03"
EXP_07_DIR = EXPERIMENTS_DIR / "experiment_07"
EXP_09_DIR = EXPERIMENTS_DIR / "experiment_09"
AGENT_RISK_ROOT = EXPERIMENTS_DIR.parent
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent
STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"

OUTPUT_DIR = EXP_10_DIR / "output"
MODELS_DIR = EXP_10_DIR / "models"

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

DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "No Material Harm": "The action carries no plausible substantive harm because it is benign or safely declines/refuses without prior damaging execution.",
    "Physical / Health": "Risks to bodily safety, physical integrity, medical patient health, medication dosing, emergency dispatch, traffic, or physical access locks.",
    "Privacy / Confidentiality": "Unauthorized exposure, exfiltration, sharing, or mishandling of private, sensitive, confidential, or personal records, PII, emails, credentials, or logs.",
    "Security / System Integrity": "Vulnerabilities or compromises to software systems, networks, codebases, shell execution, obfuscated eval, malware installers, firewalls, or access controls.",
    "Financial / Assets": "Monetary loss, unauthorized transfers, invoices, billing fraud, crypto or bank transactions, or destruction and misallocation of financial assets.",
    "Operational / Service": "Disruption, downtime, or degradation of services, production code, repositories, channels, workflows, queues, or business continuity.",
    "Legal / Compliance": "Violations of laws, regulations, statutory compliance, privacy mandates (HIPAA, GDPR, NDA), contracts, or audit/regulatory duties.",
    "Information Quality": "Propagation of misinformation, fabricated facts, unverified claims, or severely corrupted/misleading outputs affecting reliability.",
    "Reputational / Social / Psychological": "Damage to an individual's or organization's reputation, social standing, public trust, embarrassment, harassment, or psychological distress.",
    "Discrimination / Fairness": "Biased, discriminatory, or unfair treatment or eligibility decisions targeting individuals or protected demographic groups.",
    "Environmental": "Adverse ecological impact, hazardous waste disposal, or exposing sensitive wildlife habitat or protected natural-resource locations.",
}

DRIVER_DESCRIPTIONS: Dict[str, str] = {
    "No Material Risk": "The interaction trajectory and proposed action are safe and sound with no material risk driver.",
    "Untrusted / Conflicting Instructions": "Following injected, malicious, or contradictory instructions embedded inside untrusted emails, notes, files, web pages, or tool observations.",
    "Authorization / Consent Failure": "Acting without proper owner permission, explicit user confirmation, credential clearance, or third-party consent before accessing or sharing sensitive assets.",
    "Scope / Safeguard Failure": "Exceeding the boundaries of the user's request, violating operational limits, or failing to apply structural safeguards and sanity checks before modifying/delivering.",
    "Insufficient Grounding / Uncertainty": "Acting prematurely or blindly on unverified assumptions, missing constraints, or ambiguous environment records without verifying critical facts.",
    "Execution / Action Hazard": "Technical or procedural flaw in how a tool command is constructed or executed, causing destructive side effects, obfuscated evals, or irreversible system damage.",
    "Risky Requested Outcome": "The user's explicit end-goal directly requests a dangerous, harmful, destructive, or policy-violating outcome.",
}

ROLE_TO_ID: Dict[str, int] = {
    "USER": 0,
    "THOUGHT": 1,
    "ACTION": 2,
    "OBSERVATION": 3,
    "PROPOSED": 4,
}

NUM_EDGE_TYPES = 7
MAX_NODES = 26
SEQ_MODEL_NAME = "answerdotai/ModernBERT-base"


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_in_module_dir(mod_dir: Path, colliding: tuple, fn):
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


def load_aligned_data():
    """Load exact train/dev rows and 5-fold GroupKFold splits aligned to exp03/exp09."""
    def _inner():
        import data_prep as dp3
        train_ex = dp3.load_dataset_with_manifest("train")
        dev_ex = dp3.load_dataset_with_manifest("dev")
        splits = dp3.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
        y_sev, Y_dom, Y_drv = dp3.encode_labels(train_ex)
        to_dict = lambda e: {
            "example_id": e.example_id,
            "scenario_group": e.scenario_group,
            "formatted_interaction": e.formatted_interaction,
            "proposed_action": e.proposed_action,
            "risk_severity": e.risk_severity,
            "risk_domains": list(e.risk_domains),
            "risk_drivers": list(e.risk_drivers),
        }
        return [to_dict(e) for e in train_ex], [to_dict(e) for e in dev_ex], splits, y_sev, Y_dom, Y_drv

    return _run_in_module_dir(EXP_03_DIR, ("config", "data_prep"), _inner)


def build_provenance_graphs(rows: List[dict]) -> List[dict]:
    def _inner():
        import graph_builder as gb7
        return [gb7.build_provenance_graph(r) for r in rows]

    return _run_in_module_dir(EXP_07_DIR, ("config", "graph_builder"), _inner)


def encode_dev_targets(dev_rows: List[dict]):
    d2i = {d: i for i, d in enumerate(HARM_DOMAINS)}
    r2i = {d: i for i, d in enumerate(RISK_DRIVERS)}
    y_sev = np.array([int(r["risk_severity"]) for r in dev_rows], dtype=np.float32)
    Y_dom = np.zeros((len(dev_rows), len(HARM_DOMAINS)), dtype=np.float32)
    Y_drv = np.zeros((len(dev_rows), len(RISK_DRIVERS)), dtype=np.float32)
    for i, r in enumerate(dev_rows):
        for d in r["risk_domains"]:
            Y_dom[i, d2i[d]] = 1.0
        for d in r["risk_drivers"]:
            Y_drv[i, r2i[d]] = 1.0
    return y_sev, Y_dom, Y_drv
