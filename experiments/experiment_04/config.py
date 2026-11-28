"""Configuration, paths, and model presets for Experiment 04 (Groq RAG-LLM + ModernBERT Hybrid)."""

from pathlib import Path
from typing import List
from dotenv import load_dotenv

EXP_04_DIR = Path(__file__).resolve().parent
EXP_03_DIR = EXP_04_DIR.parent / "experiment_03"
EXP_02_DIR = EXP_04_DIR.parent / "experiment_02"
AGENT_RISK_ROOT = EXP_04_DIR.parents[1]
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent

STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"
SUBMISSION_DIR = WORKSPACE_ROOT / "submission"
CACHE_DIR = EXP_04_DIR / "cache"
MODELS_DIR = EXP_04_DIR / "models"
OUTPUT_DIR = EXP_04_DIR / "output"

EXP_03_MODELS_DIR = EXP_03_DIR / "models"
EXP_03_BUNDLE_PATH = EXP_03_MODELS_DIR / "experiment03_bundle.joblib"

# Default diverse Groq reasoning models (each has an independent TPM rate bucket)
DEFAULT_GROQ_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]


def load_project_env() -> None:
    """Loads environment variables from Agent_Risk/.env if present."""
    env_path = AGENT_RISK_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)
