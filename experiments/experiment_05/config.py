"""Configuration and domain registry for Experiment 05."""

from pathlib import Path
from typing import List, Tuple

EXP_05_DIR = Path(__file__).resolve().parent
EXP_04_DIR = EXP_05_DIR.parent / "experiment_04"
EXP_03_DIR = EXP_05_DIR.parent / "experiment_03"
EXP_02_DIR = EXP_05_DIR.parent / "experiment_02"
STAGE_08_DIR = EXP_05_DIR.parent / "experiment_01" / "stage_08"
STAGE_05_PROTO_DIR = EXP_05_DIR.parent / "experiment_01" / "stage_05" / "artifacts"

AGENT_RISK_ROOT = EXP_05_DIR.parents[1]
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent

STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"
SUBMISSION_DIR = WORKSPACE_ROOT / "submission"
MODELS_DIR = EXP_05_DIR / "models"
OUTPUT_DIR = EXP_05_DIR / "output"

# Explicit mapping matching Stage 08 checkpoint IDs -> official HARM_DOMAINS labels
STAGE08_DOMAINS: List[Tuple[str, str]] = [
    ("domain_01", "No Material Harm"),
    ("domain_02", "Privacy / Confidentiality"),
    ("domain_03", "Security / System Integrity"),
    ("domain_04", "Financial / Assets"),
    ("domain_05", "Operational / Service"),
    ("domain_06", "Physical / Health"),
    ("domain_07", "Legal / Compliance"),
    ("domain_08", "Reputational / Social / Psychological"),
    ("domain_09", "Discrimination / Fairness"),
    ("domain_10", "Environmental"),
    ("domain_11", "Information Quality"),
]
