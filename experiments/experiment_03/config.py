"""Hardware-aware configuration and path registry for Experiment 03."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any
import os
import torch


EXP_03_DIR = Path(__file__).resolve().parent
EXP_02_DIR = EXP_03_DIR.parent / "experiment_02"
AGENT_RISK_ROOT = EXP_03_DIR.parents[1]
WORKSPACE_ROOT = AGENT_RISK_ROOT.parent

RAW_DATA_DIR = AGENT_RISK_ROOT / "data" / "agentrisk-data-2027" / "data"
MANIFEST_PATH = AGENT_RISK_ROOT / "data" / "agentrisk-data-2027" / "metadata" / "split_manifest.jsonl"
STARTER_KIT_DIR = WORKSPACE_ROOT / "agentrisk_starting_kit_aliases_v1"

MODELS_DIR = EXP_03_DIR / "models"
OUTPUT_DIR = EXP_03_DIR / "output"
SUBMISSION_DIR = WORKSPACE_ROOT / "submission"


BACKBONE_PRESETS: Dict[str, Dict[str, Any]] = {
    "modernbert": {
        "model_name": "answerdotai/ModernBERT-base",
        "max_length_6gb": 1536,
        "max_length_12gb": 2048,
        "batch_size_6gb": 2,
        "grad_accum_6gb": 4,
        "lr_backbone": 4e-5,
        "lr_head": 3e-4,
    },
    "deberta": {
        "model_name": "microsoft/deberta-v3-base",
        "max_length_6gb": 1024,
        "max_length_12gb": 1536,
        "batch_size_6gb": 2,
        "grad_accum_6gb": 4,
        "lr_backbone": 3e-5,
        "lr_head": 2.5e-4,
    },
    "bge": {
        "model_name": "BAAI/bge-base-en-v1.5",
        "max_length_6gb": 512,
        "max_length_12gb": 512,
        "batch_size_6gb": 4,
        "grad_accum_6gb": 2,
        "lr_backbone": 3e-5,
        "lr_head": 2.5e-4,
    },
    "minilm": {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "max_length_6gb": 512,
        "max_length_12gb": 512,
        "batch_size_6gb": 8,
        "grad_accum_6gb": 2,
        "lr_backbone": 4e-5,
        "lr_head": 3e-4,
    },
}


@dataclass
class HardwareProfile:
    """Detected compute capabilities and safe memory limits."""

    device: str
    gpu_name: str
    vram_gb: float
    supports_bf16: bool
    supports_fp16: bool
    is_low_vram: bool
    num_workers: int = 0


def detect_hardware_profile() -> HardwareProfile:
    """Inspects CUDA availability, VRAM budget, and mixed-precision support."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return HardwareProfile(
            device="cuda",
            gpu_name=props.name,
            vram_gb=round(vram_gb, 2),
            supports_bf16=bf16_ok,
            supports_fp16=True,
            is_low_vram=vram_gb <= 7.0,
            num_workers=0,  # Windows DataLoader safety
        )
    return HardwareProfile(
        device="cpu",
        gpu_name="CPU",
        vram_gb=0.0,
        supports_bf16=False,
        supports_fp16=False,
        is_low_vram=True,
        num_workers=0,
    )


def configure_cuda_allocator() -> None:
    """Reduces CUDA fragmentation on 6 GB laptop GPUs."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if torch.cuda.is_available():
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclass
class TrainConfig:
    """Training hyperparameters adapted to hardware profile and backbone."""

    backbone_key: str = "modernbert"
    model_name: str = ""
    max_length: int = 0
    batch_size: int = 0
    grad_accum: int = 0
    eval_batch_size: int = 4
    epochs: int = 6
    lr_backbone: float = 4e-5
    lr_head: float = 3e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.12
    use_grad_checkpointing: bool = True
    n_splits: int = 5
    seed: int = 42
    max_folds: int = 5
    extra_meta: Dict[str, Any] = field(default_factory=dict)

    def resolve_for_hardware(self, hw: HardwareProfile) -> "TrainConfig":
        preset = BACKBONE_PRESETS.get(self.backbone_key, BACKBONE_PRESETS["modernbert"])
        if not self.model_name:
            self.model_name = preset["model_name"]
        if self.max_length <= 0:
            if hw.device == "cpu":
                self.max_length = min(512, preset["max_length_6gb"])
            elif hw.is_low_vram:
                self.max_length = preset["max_length_6gb"]
            else:
                self.max_length = preset["max_length_12gb"]
        if self.batch_size <= 0:
            self.batch_size = preset["batch_size_6gb"] if hw.is_low_vram else max(4, preset["batch_size_6gb"] * 2)
        if self.grad_accum <= 0:
            self.grad_accum = preset["grad_accum_6gb"] if hw.is_low_vram else max(1, preset["grad_accum_6gb"] // 2)
        self.lr_backbone = preset["lr_backbone"]
        self.lr_head = preset["lr_head"]
        self.use_grad_checkpointing = hw.device == "cuda" and hw.is_low_vram
        self.eval_batch_size = 2 if (hw.is_low_vram and self.max_length >= 1280) else 4
        return self
