"""
Memory-Safe Multi-Task Long-Context Transformer for RTX 3050 (6 GB VRAM).

Jointly predicts:
  - Subtask 2a: 11 Harm Domains (BCEWithLogitsLoss with bounded positive class weighting)
  - Subtask 2b: 7 Risk Drivers (BCEWithLogitsLoss with bounded positive class weighting)
  - Subtask 1:  Ordinal Cumulative Link (4 thresholds Y > 1..4) + Continuous SmoothL1 regression
"""

import gc
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, DataCollatorWithPadding, get_cosine_schedule_with_warmup

from config import HardwareProfile, TrainConfig
from data_prep import AgentRiskExample, HARM_DOMAINS, RISK_DRIVERS, format_packed_trajectory


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PackedTrajectoryDataset(Dataset):
    """Tokenizes packed trajectories once per split for fast dynamic-padded loading."""

    def __init__(
        self,
        examples: List[AgentRiskExample],
        tokenizer: AutoTokenizer,
        max_length: int,
        Y_domains: Optional[np.ndarray] = None,
        Y_drivers: Optional[np.ndarray] = None,
        y_severity: Optional[np.ndarray] = None,
    ):
        texts = [format_packed_trajectory(ex) for ex in examples]
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.Y_domains = Y_domains
        self.Y_drivers = Y_drivers
        self.y_severity = y_severity

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item: Dict[str, object] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.Y_domains is not None:
            item["y_dom"] = self.Y_domains[idx].astype(np.float32)
            item["y_drv"] = self.Y_drivers[idx].astype(np.float32)
            item["y_sev"] = float(self.y_severity[idx])
        return item


class MultiTaskCollator:
    """Dynamic padding collator preserving multi-task target tensors."""

    def __init__(self, tokenizer: AutoTokenizer, pad_to_multiple_of: int = 8):
        self.pad_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        has_labels = "y_dom" in features[0]
        text_feats = [{"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]} for f in features]
        batch = self.pad_collator(text_feats)
        if has_labels:
            batch["y_dom"] = torch.tensor(np.stack([f["y_dom"] for f in features]), dtype=torch.float32)
            batch["y_drv"] = torch.tensor(np.stack([f["y_drv"] for f in features]), dtype=torch.float32)
            batch["y_sev"] = torch.tensor([f["y_sev"] for f in features], dtype=torch.float32)
        return batch


class AttentionMeanPooler(nn.Module):
    """Combines masked mean pooling and learned attention pooling across token states."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        # Masked mean pooling
        denom = mask.sum(dim=1).clamp(min=1e-6)
        mean_pool = (hidden_states * mask).sum(dim=1) / denom

        # Masked attention pooling
        logits = self.attn_score(hidden_states).squeeze(-1)
        logits = logits.masked_fill(attention_mask == 0, -1e4)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)
        attn_pool = (hidden_states * weights).sum(dim=1)
        return torch.cat([mean_pool, attn_pool], dim=-1)


def _load_hf_config(model_name: str) -> AutoConfig:
    try:
        return AutoConfig.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoConfig.from_pretrained(model_name)


def _load_hf_tokenizer(model_name: str) -> AutoTokenizer:
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)


def _load_hf_model(model_name: str, config: AutoConfig) -> AutoModel:
    try:
        return AutoModel.from_pretrained(model_name, config=config, local_files_only=True)
    except OSError:
        return AutoModel.from_pretrained(model_name, config=config)


class MultiTaskRiskTransformer(nn.Module):
    """Shared Transformer backbone with Domain (2a), Driver (2b), and Ordinal Severity (1) heads."""

    def __init__(self, model_name: str, num_domains: int = 11, num_drivers: int = 7, use_grad_checkpointing: bool = True):
        super().__init__()
        self.config = _load_hf_config(model_name)
        if hasattr(self.config, "reference_compile"):
            self.config.reference_compile = False
        if hasattr(self.config, "use_cache"):
            self.config.use_cache = False
        self.backbone = _load_hf_model(model_name, config=self.config)
        if use_grad_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.backbone.gradient_checkpointing_enable()

        h = self.config.hidden_size
        self.pooler = AttentionMeanPooler(h)
        feat_dim = h * 2

        self.shared_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.20),
            nn.Linear(feat_dim, h),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.domain_head = nn.Linear(h, num_domains)
        self.driver_head = nn.Linear(h, num_drivers)
        self.sev_ord_head = nn.Linear(h, 4)     # P(Y > 1), P(Y > 2), P(Y > 3), P(Y > 4)
        self.sev_scalar_head = nn.Linear(h, 1)  # Continuous severity in ~[1, 5]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self.pooler(outputs.last_hidden_state, attention_mask)
        shared = self.shared_proj(pooled)
        return {
            "dom_logits": self.domain_head(shared),
            "drv_logits": self.driver_head(shared),
            "sev_ord_logits": self.sev_ord_head(shared),
            "sev_scalar": self.sev_scalar_head(shared).squeeze(-1),
        }


def _compute_pos_weights(y_mat: np.ndarray, max_weight: float = 2.5) -> torch.Tensor:
    pos = np.maximum(y_mat.sum(axis=0), 1.0)
    neg = np.maximum(len(y_mat) - pos, 1.0)
    weights = np.power(neg / pos, 0.25)
    weights = np.clip(weights, 1.0, max_weight)
    return torch.tensor(weights, dtype=torch.float32)


def _init_head_priors(
    model: MultiTaskRiskTransformer,
    Y_dom_tr: np.ndarray,
    Y_drv_tr: np.ndarray,
    y_sev_tr: np.ndarray,
) -> None:
    """Initializes classification/regression head biases to training priors for fast convergence."""
    with torch.no_grad():
        p_dom = np.clip(Y_dom_tr.mean(axis=0), 1e-3, 1.0 - 1e-3)
        model.domain_head.bias.copy_(torch.tensor(np.log(p_dom / (1.0 - p_dom)), dtype=torch.float32))
        p_drv = np.clip(Y_drv_tr.mean(axis=0), 1e-3, 1.0 - 1e-3)
        model.driver_head.bias.copy_(torch.tensor(np.log(p_drv / (1.0 - p_drv)), dtype=torch.float32))
        p_ord = np.clip(np.array([(y_sev_tr > k).mean() for k in range(1, 5)]), 1e-3, 1.0 - 1e-3)
        model.sev_ord_head.bias.copy_(torch.tensor(np.log(p_ord / (1.0 - p_ord)), dtype=torch.float32))
        model.sev_scalar_head.bias.fill_(float(np.mean(y_sev_tr)))


def _quick_jaccard(y_mat: np.ndarray, probs: np.ndarray) -> float:
    """Fast proxy Jaccard (threshold=0.5 / top-1 fallback) for checkpoint selection."""
    total = 0.0
    for i in range(len(y_mat)):
        t_idx = set(np.where(y_mat[i] > 0.5)[0].tolist())
        if probs[i, 0] >= 0.5:
            p_idx = {0}
        else:
            active_scores = probs[i, 1:]
            order = np.argsort(active_scores)[::-1]
            top1 = int(order[0]) + 1
            top2 = int(order[1]) + 1
            p_idx = {top1, top2} if active_scores[order[1]] >= 0.35 else {top1}
        total += len(t_idx & p_idx) / max(1, len(t_idx | p_idx))
    return total / max(1, len(y_mat))


@torch.no_grad()
def predict_transformer_fold(
    model: MultiTaskRiskTransformer,
    loader: DataLoader,
    hw: HardwareProfile,
) -> Dict[str, np.ndarray]:
    model.eval()
    dom_list, drv_list, ord_list, scalar_list = [], [], [], []
    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    use_amp = hw.device == "cuda"

    for batch in loader:
        input_ids = batch["input_ids"].to(hw.device)
        attention_mask = batch["attention_mask"].to(hw.device)
        with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        dom_list.append(torch.sigmoid(out["dom_logits"]).float().cpu().numpy())
        drv_list.append(torch.sigmoid(out["drv_logits"]).float().cpu().numpy())
        ord_p = torch.sigmoid(out["sev_ord_logits"]).float().cpu().numpy()
        for k in range(1, 4):
            ord_p[:, k] = np.minimum(ord_p[:, k], ord_p[:, k - 1])
        ord_list.append(ord_p)
        scalar_list.append(out["sev_scalar"].float().cpu().numpy())

    ord_probs = np.vstack(ord_list)
    sev_scalar = np.concatenate(scalar_list)
    sev_expected = 1.0 + np.sum(ord_probs, axis=1)
    sev_cont = np.clip(0.5 * sev_expected + 0.5 * sev_scalar, 1.0, 5.0).astype(np.float32)
    return {
        "domain_probs": np.vstack(dom_list).astype(np.float32),
        "driver_probs": np.vstack(drv_list).astype(np.float32),
        "severity_ord_probs": ord_probs.astype(np.float32),
        "severity_cont": sev_cont,
    }


def train_transformer_fold(
    fold_idx: int,
    train_examples: List[AgentRiskExample],
    val_examples: List[AgentRiskExample],
    Y_dom_tr: np.ndarray,
    Y_drv_tr: np.ndarray,
    y_sev_tr: np.ndarray,
    Y_dom_val: np.ndarray,
    Y_drv_val: np.ndarray,
    y_sev_val: np.ndarray,
    cfg: TrainConfig,
    hw: HardwareProfile,
    save_path: Path,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Trains one CV fold with VRAM-safe AMP + gradient accumulation + best checkpointing."""
    set_all_seeds(cfg.seed + fold_idx)
    tokenizer = _load_hf_tokenizer(cfg.model_name)
    collator = MultiTaskCollator(tokenizer=tokenizer)

    ds_tr = PackedTrajectoryDataset(train_examples, tokenizer, cfg.max_length, Y_dom_tr, Y_drv_tr, y_sev_tr)
    ds_val = PackedTrajectoryDataset(val_examples, tokenizer, cfg.max_length, Y_dom_val, Y_drv_val, y_sev_val)

    train_loader = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator, num_workers=hw.num_workers)
    val_loader = DataLoader(ds_val, batch_size=cfg.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=hw.num_workers)

    model = MultiTaskRiskTransformer(
        model_name=cfg.model_name,
        num_domains=len(HARM_DOMAINS),
        num_drivers=len(RISK_DRIVERS),
        use_grad_checkpointing=cfg.use_grad_checkpointing,
    )
    _init_head_priors(model, Y_dom_tr, Y_drv_tr, y_sev_tr)
    model = model.to(hw.device)

    pos_w_dom = _compute_pos_weights(Y_dom_tr, max_weight=2.5).to(hw.device)
    pos_w_drv = _compute_pos_weights(Y_drv_tr, max_weight=2.5).to(hw.device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg.lr_backbone},
            {"params": head_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(total_steps * cfg.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    use_amp = hw.device == "cuda"
    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    use_scaler = use_amp and (not hw.supports_bf16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1e9
    best_preds: Optional[Dict[str, np.ndarray]] = None
    best_stats: Dict[str, float] = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(hw.device)
            attention_mask = batch["attention_mask"].to(hw.device)
            y_dom = batch["y_dom"].to(hw.device)
            y_drv = batch["y_drv"].to(hw.device)
            y_sev = batch["y_sev"].to(hw.device)
            y_ord = torch.stack([(y_sev > k).float() for k in range(1, 5)], dim=1)

            with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                loss_dom = F.binary_cross_entropy_with_logits(out["dom_logits"], y_dom, pos_weight=pos_w_dom)
                loss_drv = F.binary_cross_entropy_with_logits(out["drv_logits"], y_drv, pos_weight=pos_w_drv)
                loss_ord = F.binary_cross_entropy_with_logits(out["sev_ord_logits"], y_ord)
                loss_reg = F.smooth_l1_loss(out["sev_scalar"], y_sev, beta=0.4)
                loss = (1.3 * loss_dom + 1.0 * loss_drv + 0.7 * loss_ord + 0.35 * loss_reg) / cfg.grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running_loss += float(loss.item()) * cfg.grad_accum

            if step % cfg.grad_accum == 0 or step == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_preds = predict_transformer_fold(model, val_loader, hw)
        j2a = _quick_jaccard(Y_dom_val, val_preds["domain_probs"])
        j2b = _quick_jaccard(Y_drv_val, val_preds["driver_probs"])
        mae1 = float(np.mean(np.abs(y_sev_val - np.round(val_preds["severity_cont"]))))
        combo = 0.50 * j2a + 0.30 * j2b - 0.25 * mae1

        avg_loss = running_loss / max(1, len(train_loader))
        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        print(
            f"  [Fold {fold_idx + 1} | Epoch {epoch}/{cfg.epochs}] "
            f"loss={avg_loss:.4f} | val_jacc2a={j2a:.4f} | val_jacc2b={j2b:.4f} | val_mae={mae1:.4f} | peak_vram={peak_gb:.2f}GB"
        )

        if combo > best_score:
            best_score = combo
            best_preds = val_preds
            best_stats = {"val_jacc2a_proxy": j2a, "val_jacc2b_proxy": j2b, "val_mae_proxy": mae1, "best_epoch": epoch}
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "model_name": cfg.model_name,
                    "max_length": cfg.max_length,
                    "backbone_key": cfg.backbone_key,
                },
                save_path,
            )

    del model, optimizer, scheduler, train_loader, val_loader, ds_tr, ds_val
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert best_preds is not None
    return best_preds, best_stats


@torch.no_grad()
def infer_neural_checkpoints(
    ckpt_paths: List[Path],
    examples: List[AgentRiskExample],
    hw: HardwareProfile,
) -> Dict[str, np.ndarray]:
    """Runs fold-averaged inference across saved neural checkpoints."""
    agg_dom, agg_drv, agg_sev = [], [], []
    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_name = ckpt["model_name"]
        max_len = int(ckpt["max_length"])
        tokenizer = _load_hf_tokenizer(model_name)
        collator = MultiTaskCollator(tokenizer=tokenizer)
        ds = PackedTrajectoryDataset(examples, tokenizer, max_len)
        loader = DataLoader(ds, batch_size=2 if hw.is_low_vram else 4, shuffle=False, collate_fn=collator, num_workers=0)

        model = MultiTaskRiskTransformer(
            model_name=model_name,
            num_domains=len(HARM_DOMAINS),
            num_drivers=len(RISK_DRIVERS),
            use_grad_checkpointing=False,
        )
        model.load_state_dict(ckpt["state_dict"])
        model.to(hw.device)
        preds = predict_transformer_fold(model, loader, hw)
        agg_dom.append(preds["domain_probs"])
        agg_drv.append(preds["driver_probs"])
        agg_sev.append(preds["severity_cont"])

        del model, ckpt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "domain_probs": np.mean(agg_dom, axis=0).astype(np.float32),
        "driver_probs": np.mean(agg_drv, axis=0).astype(np.float32),
        "severity_cont": np.mean(agg_sev, axis=0).astype(np.float32),
    }
