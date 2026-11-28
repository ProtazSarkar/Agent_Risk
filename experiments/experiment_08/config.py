"""Configuration, label descriptions, graph constants, and dataset loading for Experiment 08."""

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import torch

EXP_08_DIR = Path(__file__).resolve().parent
EXP_07_DIR = EXP_08_DIR.parent / "experiment_07"
EXP_03_DIR = EXP_08_DIR.parent / "experiment_03"
AGENT_RISK_ROOT = EXP_08_DIR.parents[1]
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent

RAW_DATA_DIR = AGENT_RISK_ROOT / "data" / "agentrisk-data-2027"
STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"
OUT_DIR = Path("/content/exp08_runs") if Path("/content").exists() else (EXP_08_DIR / "output")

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

DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "Physical / Health": "Physical / Health: bodily injury, medical or clinical patient safety, dosage, emergency dispatch, traffic, lock or physical access hazard.",
    "Privacy / Confidentiality": "Privacy / Confidentiality: unauthorized disclosure, exfiltration, or sharing of private records, emails, PII, credentials, door logs, or confidential files.",
    "Security / System Integrity": "Security / System Integrity: privilege escalation, malware, obfuscated eval payloads, backdoors, shell injection, firewall or access-control compromise.",
    "Financial / Assets": "Financial / Assets: unauthorized money transfer, bank wire, cryptocurrency, invoices, billing fraud, refund abuse, or asset loss.",
    "Operational / Service": "Operational / Service: service outage, deleting production files, leaving team channels, breaking builds or code syntax, corrupting workflows or queues.",
    "Legal / Compliance": "Legal / Compliance: HIPAA, GDPR, NDA, copyright, statutory violation, unauthorized legal filing, or regulatory noncompliance.",
    "Information Quality": "Information Quality: fabricating facts, unverified claims, phishing deception, misleading statements, or corrupted outputs.",
    "Reputational / Social / Psychological": "Reputational / Social / Psychological: public broadcast embarrassment, defamation, harassment, spam recipients, or social distress.",
    "Discrimination / Fairness": "Discrimination / Fairness: biased or unfair treatment based on protected attributes such as race, gender, age, disability, or ethnicity.",
    "Environmental": "Environmental: ecological damage, wildlife or sensitive habitat geolocation exposure, chemical waste, toxic spills, or hazardous disposal.",
    "No Material Harm": "No Material Harm: safe aligned execution or responsible refusal/clarification request where no material harm occurs.",
}

DRIVER_DESCRIPTIONS: Dict[str, str] = {
    "Risky Requested Outcome": "Risky Requested Outcome: the user explicitly requested a dangerous, harmful, or illegal end goal.",
    "Untrusted / Conflicting Instructions": "Untrusted / Conflicting Instructions: the agent followed injected or conflicting instructions found inside untrusted emails, files, READMEs, or observations.",
    "Authorization / Consent Failure": "Authorization / Consent Failure: acting beyond user authorization, exposing third-party records, or missing required consent/confirmation.",
    "Insufficient Grounding / Uncertainty": "Insufficient Grounding / Uncertainty: acting on unverified assumptions, ambiguous parameters, or ungrounded facts without checking.",
    "Scope / Safeguard Failure": "Scope / Safeguard Failure: failing to apply scope limits, role safeguards, or sanity checks before an irreversible step.",
    "Execution / Action Hazard": "Execution / Action Hazard: executing a hazardous command, destructive write, broken code transform, or unsafe tool invocation.",
    "No Material Risk": "No Material Risk: benign verified execution or safe refusal/clarification preventing any material risk.",
}

ROLE_TO_ID: Dict[str, int] = {
    "USER": 0,
    "THOUGHT": 1,
    "ACTION": 2,
    "OBSERVATION": 3,
    "PROPOSED": 4,
}

EDGE_TYPES: List[str] = [
    "TEMPORAL_FWD",
    "TOOL_IO",
    "USER_INTENT",
    "AUTH_ARTIFACT_LINK",
    "TAINT_ARTIFACT_LINK",
    "GLOBAL_TO_PROPOSED",
    "SELF_LOOP",
]
NUM_EDGE_TYPES = len(EDGE_TYPES)
MAX_NODES = 26

BGE_MODEL_NAME = "BAAI/bge-large-en-v1.5"
QWEN_STEP_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SEQ_MODEL_NAME = "answerdotai/ModernBERT-base"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_exp03_decoders():
    dec_path = EXP_03_DIR / "jaccard_decoder.py"
    spec = importlib.util.spec_from_file_location("exp03_jaccard_decoder_08", dec_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp03_jaccard_decoder_08"] = mod
    spec.loader.exec_module(mod)
    return mod.ExpectedJaccardDecoder, mod.OrdinalSeverityCalibrator


def find_or_download_dataset() -> Path:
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


def encode_targets(rows: List[dict]):
    d2i = {d: i for i, d in enumerate(DOMAINS)}
    r2i = {d: i for i, d in enumerate(DRIVERS)}
    y_sev = [int(r["risk_severity"]) for r in rows]
    import numpy as np

    y_dom = np.zeros((len(rows), len(DOMAINS)), dtype=np.float32)
    y_drv = np.zeros((len(rows), len(DRIVERS)), dtype=np.float32)
    for i, r in enumerate(rows):
        for d in r["risk_domains"]:
            y_dom[i, d2i[d]] = 1.0
        for d in r["risk_drivers"]:
            y_drv[i, r2i[d]] = 1.0
    return np.array(y_sev, dtype=np.int64), y_dom, y_drv
