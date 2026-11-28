"""5-Fold Provenance-Annotated Sequence Cross-Encoder (ModernBERT-base) for Experiment 08."""

import gc
import math
import random
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, DataCollatorWithPadding, get_cosine_schedule_with_warmup

from config import DOMAINS, DRIVERS, SEQ_MODEL_NAME
from dual_rgat import quick_val_score


class SeqTrajectoryDataset(Dataset):
    def __init__(self, texts: List[str], tok, max_length: int, y_sev=None, y_dom=None, y_drv=None):
        enc = tok(texts, truncation=True, max_length=max_length, padding=False)
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.sev = y_sev
        self.dom = y_dom
        self.drv = y_drv

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        item = {"input_ids": self.ids[idx], "attention_mask": self.mask[idx]}
        if self.sev is not None:
            item["sev"] = int(self.sev[idx])
            item["dom"] = self.dom[idx]
            item["drv"] = self.drv[idx]
        return item


class SeqCollator:
    def __init__(self, tok):
        self.pad = DataCollatorWithPadding(tokenizer=tok, pad_to_multiple_of=8)

    def __call__(self, batch: List[dict]) -> dict:
        has_y = "dom" in batch[0]
        out = self.pad([{"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]} for b in batch])
        if has_y:
            out["sev"] = torch.tensor([b["sev"] for b in batch], dtype=torch.long)
            out["dom"] = torch.tensor(np.stack([b["dom"] for b in batch]), dtype=torch.float32)
            out["drv"] = torch.tensor(np.stack([b["drv"] for b in batch]), dtype=torch.float32)
        return out


class AttentionMeanPooler(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden_size, hidden_size // 2), nn.Tanh(), nn.Linear(hidden_size // 2, 1))

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Compute pooling in float32 to prevent -1e9 overflow under FP16 autocast on T4
        h = hidden.float()
        m = mask.float().unsqueeze(-1)
        mean_pool = (h * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1.0)
        att_logits = self.score(h).squeeze(-1).float().masked_fill(mask == 0, -1e9)
        att_w = torch.softmax(att_logits, dim=-1).unsqueeze(-1)
        att_pool = (h * att_w).sum(dim=1)
        return torch.cat([mean_pool, att_pool], dim=-1)


class ModernBERTProvenanceEncoder(nn.Module):
    def __init__(self, model_name: str, n_domains: int, n_drivers: int):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        cfg.attention_dropout = 0.1
        self.backbone = AutoModel.from_pretrained(model_name, config=cfg)
        h = cfg.hidden_size
        self.pooler = AttentionMeanPooler(h)
        self.head_proj = nn.Sequential(nn.Linear(h * 2, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.20))
        self.sev_head = nn.Linear(h, 5)
        self.dom_head = nn.Linear(h, n_domains)
        self.drv_head = nn.Linear(h, n_drivers)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        z = self.head_proj(self.pooler(out.last_hidden_state, attention_mask))
        return self.sev_head(z), self.dom_head(z), self.drv_head(z)


@torch.no_grad()
def predict_seq(model: nn.Module, ds: Dataset, collator, device: torch.device, amp_dtype: Optional[torch.dtype]):
    model.eval()
    dl = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collator)
    s_list, d_list, r_list = [], [], []
    levels = torch.arange(1.0, 6.0, device=device)
    use_amp = device.type == "cuda" and amp_dtype is not None
    for batch in dl:
        ids = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            sl, dl_, rl = model(ids, mask)
        s_list.append((torch.softmax(sl.float(), dim=-1) * levels).sum(dim=-1).cpu().numpy())
        d_list.append(torch.sigmoid(dl_.float()).cpu().numpy())
        r_list.append(torch.sigmoid(rl.float()).cpu().numpy())
    return np.concatenate(s_list), np.vstack(d_list), np.vstack(r_list)


def train_5fold_sequence(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    train_rows: List[dict],
    y_sev: np.ndarray,
    y_dom: np.ndarray,
    y_drv: np.ndarray,
    groups: np.ndarray,
    device: torch.device,
    model_name: str = SEQ_MODEL_NAME,
    max_length: int = 1536,
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 3e-5,
    seed: int = 42,
):
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    collator = SeqCollator(tok)
    tr_texts = [g["packed_seq"] for g in train_graphs]
    dv_texts = [g["packed_seq"] for g in dev_graphs]
    dev_ds = SeqTrajectoryDataset(dv_texts, tok, max_length=max_length)

    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    gkf = GroupKFold(n_splits=5)
    oof_sev = np.zeros(len(train_graphs), dtype=np.float32)
    oof_dom = np.zeros((len(train_graphs), len(DOMAINS)), dtype=np.float32)
    oof_drv = np.zeros((len(train_graphs), len(DRIVERS)), dtype=np.float32)
    dev_s_f, dev_d_f, dev_r_f = [], [], []
    levels = torch.arange(1.0, 6.0, device=device)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(tr_texts, groups=groups), start=1):
        random.seed(seed + fold)
        np.random.seed(seed + fold)
        torch.manual_seed(seed + fold)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
        sub_tr_pos, sub_es_pos = next(gss.split(tr_idx, groups=groups[tr_idx]))
        tr_sub, es_sub = tr_idx[sub_tr_pos], tr_idx[sub_es_pos]

        ds_tr = SeqTrajectoryDataset([tr_texts[i] for i in tr_sub], tok, max_length, y_sev[tr_sub], y_dom[tr_sub], y_drv[tr_sub])
        ds_es = SeqTrajectoryDataset([tr_texts[i] for i in es_sub], tok, max_length)
        ds_va = SeqTrajectoryDataset([tr_texts[i] for i in va_idx], tok, max_length)
        es_rows = [train_rows[i] for i in es_sub]

        model = ModernBERTProvenanceEncoder(model_name, len(DOMAINS), len(DRIVERS)).to(device)
        if hasattr(model.backbone, "gradient_checkpointing_enable"):
            model.backbone.gradient_checkpointing_enable()

        opt = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": lr, "weight_decay": 0.01},
            {"params": list(model.pooler.parameters()) + list(model.head_proj.parameters()) + list(model.sev_head.parameters()) + list(model.dom_head.parameters()) + list(model.drv_head.parameters()), "lr": lr * 4.0, "weight_decay": 0.01},
        ])
        total_steps = max(1, math.ceil(math.ceil(len(ds_tr) / batch_size) / grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, int(0.1 * total_steps)), num_training_steps=total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        loss_l1 = nn.SmoothL1Loss(beta=0.35)
        loss_ce = nn.CrossEntropyLoss()
        loss_bce = nn.BCEWithLogitsLoss()

        best_es = -1e9
        best_state: Optional[dict] = None
        for ep in range(1, epochs + 1):
            model.train()
            dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collator)
            opt.zero_grad(set_to_none=True)
            for step, batch in enumerate(dl_tr, start=1):
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                sev_t = batch["sev"].to(device, non_blocking=True)
                dom_t = batch["dom"].to(device, non_blocking=True)
                drv_t = batch["drv"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(amp_dtype is not None)):
                    sl, dl_, rl = model(ids, mask)
                    exp_s = (torch.softmax(sl.float(), dim=-1) * levels).sum(dim=-1)
                    loss_s = loss_l1(exp_s, sev_t.float()) + 0.35 * loss_ce(sl.float(), sev_t - 1)
                    loss = (0.45 * loss_s + loss_bce(dl_.float(), dom_t * 0.96 + 0.02) + 0.85 * loss_bce(rl.float(), drv_t * 0.96 + 0.02)) / grad_accum

                scaler.scale(loss).backward()
                if step % grad_accum == 0 or step == len(dl_tr):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

            if ep >= 2:
                es_s, es_d, es_r = predict_seq(model, ds_es, collator, device=device, amp_dtype=amp_dtype)
                es_mae, es_j2a, es_j2b = quick_val_score(es_rows, es_s, es_d, es_r)
                sc = es_j2a + 0.4 * es_j2b - 0.25 * es_mae
                if sc > best_es:
                    best_es = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        va_s, va_d, va_r = predict_seq(model, ds_va, collator, device=device, amp_dtype=amp_dtype)
        oof_sev[va_idx], oof_dom[va_idx], oof_drv[va_idx] = va_s, va_d, va_r
        ds_, dd_, dr_ = predict_seq(model, dev_ds, collator, device=device, amp_dtype=amp_dtype)
        dev_s_f.append(ds_)
        dev_d_f.append(dd_)
        dev_r_f.append(dr_)
        f_mae, f_j2a, f_j2b = quick_val_score([train_rows[i] for i in va_idx], va_s, va_d, va_r)
        print(f"  ModernBERT-Prov Fold {fold}/5 | OOF Val MAE={f_mae:.4f} J2a={f_j2a:.4f} J2b={f_j2b:.4f}")

        del model, opt, sched, scaler, best_state
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return oof_sev, oof_dom, oof_drv, np.mean(dev_s_f, axis=0), np.mean(dev_d_f, axis=0), np.mean(dev_r_f, axis=0)
