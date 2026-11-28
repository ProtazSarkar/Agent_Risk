"""Fold-by-Fold Trainer & Evaluator for Experiment 09 (Joint ModernBERT + Provenance R-GAT)."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from config import (
    EXP_03_DIR,
    HARM_DOMAINS,
    MODELS_DIR,
    OUTPUT_DIR,
    RISK_DRIVERS,
    STARTER_KIT_DIR,
    TrainConfig09,
    build_provenance_graphs,
    configure_cuda_env,
    get_amp_config,
    load_exp03_aligned_splits,
    set_all_seeds,
)
from graph_span_dataset import JointGraphDataset, collate_joint_batches, pack_graph_tokens
from joint_model import JointModernBERTRGAT


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model_name)


def _compute_pos_weights(y_mat: np.ndarray, max_weight: float = 2.5) -> torch.Tensor:
    pos = np.maximum(y_mat.sum(axis=0), 1.0)
    neg = np.maximum(len(y_mat) - pos, 1.0)
    w = np.power(neg / pos, 0.25)
    return torch.tensor(np.clip(w, 1.0, max_weight), dtype=torch.float32)


def _init_head_priors(model: JointModernBERTRGAT, Y_dom_tr: np.ndarray, Y_drv_tr: np.ndarray, y_sev_tr: np.ndarray) -> None:
    """Initialize output head biases to training priors for stable multi-task convergence."""
    with torch.no_grad():
        p_dom = np.clip(Y_dom_tr.mean(axis=0), 1e-3, 1.0 - 1e-3)
        model.dom_head.bias.copy_(torch.tensor(np.log(p_dom / (1.0 - p_dom)), dtype=torch.float32))
        p_drv = np.clip(Y_drv_tr.mean(axis=0), 1e-3, 1.0 - 1e-3)
        model.drv_head.bias.copy_(torch.tensor(np.log(p_drv / (1.0 - p_drv)), dtype=torch.float32))
        p_rsk = float(np.clip(1.0 - Y_dom_tr[:, 0].mean(), 1e-3, 1.0 - 1e-3))
        model.risky_head.bias.fill_(math.log(p_rsk / (1.0 - p_rsk)))
        p_ord = np.clip(np.array([(y_sev_tr > k).mean() for k in range(1, 5)]), 1e-3, 1.0 - 1e-3)
        model.sev_ord_head.bias.copy_(torch.tensor(np.log(p_ord / (1.0 - p_ord)), dtype=torch.float32))
        model.sev_scalar_head.bias.fill_(float(np.mean(y_sev_tr)))


def _quick_jaccard(y_mat: np.ndarray, probs: np.ndarray) -> float:
    total = 0.0
    for i in range(len(y_mat)):
        t_idx = set(np.where(y_mat[i] > 0.5)[0].tolist())
        if probs[i, 0] >= 0.5:
            p_idx = {0}
        else:
            act = probs[i, 1:]
            order = np.argsort(act)[::-1]
            t1, t2 = int(order[0]) + 1, int(order[1]) + 1
            p_idx = {t1, t2} if act[order[1]] >= 0.35 else {t1}
        total += len(t_idx & p_idx) / max(1, len(t_idx | p_idx))
    return total / max(1, len(y_mat))


def _compute_loss(out: Dict[str, torch.Tensor], batch: dict, pos_w_dom: torch.Tensor, pos_w_drv: torch.Tensor) -> torch.Tensor:
    y_dom = batch["dom"]
    y_drv = batch["drv"]
    y_sev = batch["sev"]
    y_ord = torch.stack([(y_sev > k).float() for k in range(1, 5)], dim=1)
    y_risky = 1.0 - y_dom[:, 0]

    loss_dom = F.binary_cross_entropy_with_logits(out["dom_logits"], y_dom, pos_weight=pos_w_dom)
    loss_drv = F.binary_cross_entropy_with_logits(out["drv_logits"], y_drv, pos_weight=pos_w_drv)
    loss_rsk = F.binary_cross_entropy_with_logits(out["risky_logits"], y_risky)
    loss_ord = F.binary_cross_entropy_with_logits(out["sev_ord_logits"], y_ord)
    loss_reg = F.smooth_l1_loss(out["sev_scalar"], y_sev, beta=0.4)
    return 1.3 * loss_dom + 1.0 * loss_drv + 0.35 * loss_rsk + 0.7 * loss_ord + 0.35 * loss_reg


@torch.no_grad()
def predict_loader(model: JointModernBERTRGAT, loader: DataLoader, device: torch.device, amp_dtype: torch.dtype) -> Dict[str, np.ndarray]:
    model.eval()
    dom_l, drv_l, rsk_l, ord_l, sc_l = [], [], [], [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(b)
        dom_l.append(torch.sigmoid(out["dom_logits"]).float().cpu().numpy())
        drv_l.append(torch.sigmoid(out["drv_logits"]).float().cpu().numpy())
        rsk_l.append(torch.sigmoid(out["risky_logits"]).float().cpu().numpy())
        ord_p = torch.sigmoid(out["sev_ord_logits"]).float().cpu().numpy()
        for k in range(1, 4):
            ord_p[:, k] = np.minimum(ord_p[:, k], ord_p[:, k - 1])
        ord_l.append(ord_p)
        sc_l.append(out["sev_scalar"].float().cpu().numpy())

    ord_probs = np.vstack(ord_l)
    sc = np.concatenate(sc_l)
    sev_cont = np.clip(0.5 * (1.0 + ord_probs.sum(axis=1)) + 0.5 * sc, 1.0, 5.0).astype(np.float32)
    return {
        "dom": np.vstack(dom_l).astype(np.float32),
        "drv": np.vstack(drv_l).astype(np.float32),
        "rsk": np.concatenate(rsk_l).astype(np.float32),
        "sev": sev_cont,
    }


def _run_phase(
    model: JointModernBERTRGAT,
    train_loader: DataLoader,
    es_loader: DataLoader,
    y_dom_es: np.ndarray,
    y_drv_es: np.ndarray,
    y_sev_es: np.ndarray,
    pos_w_dom: torch.Tensor,
    pos_w_drv: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    epochs: int,
    grad_accum: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_scaler: bool,
    phase_tag: str,
    best_score: float,
    best_state: Optional[dict],
) -> Tuple[float, Optional[dict]]:
    use_amp = device.type == "cuda"
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(b)
                loss = _compute_loss(out, b, pos_w_dom, pos_w_drv) / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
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

        es_pred = predict_loader(model, es_loader, device, amp_dtype)
        # Mildly blend risky head into NMH for checkpoint selection
        dom_eval = es_pred["dom"].copy()
        dom_eval[:, 0] = 0.70 * dom_eval[:, 0] + 0.30 * (1.0 - es_pred["rsk"])
        j2a = _quick_jaccard(y_dom_es, dom_eval)
        j2b = _quick_jaccard(y_drv_es, es_pred["drv"])
        mae = float(np.mean(np.abs(y_sev_es - np.round(es_pred["sev"]))))
        combo = 0.55 * j2a + 0.30 * j2b - 0.25 * mae
        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        print(
            f"  [{phase_tag} Ep {ep}/{epochs}] loss={run_loss / max(1, len(train_loader)):.4f} | "
            f"es_j2a={j2a:.4f} es_j2b={j2b:.4f} es_mae={mae:.4f} | peak_vram={peak_gb:.2f}GB",
            flush=True,
        )
        if combo > best_score:
            best_score = combo
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_score, best_state


def run_smoke_test(train_packed: List[dict], y_sev: np.ndarray, Y_dom: np.ndarray, Y_drv: np.ndarray, cfg: TrainConfig09, fresh: bool = True) -> None:
    """Verify exact gradient flow back into ModernBERT & check 6 GB VRAM safety."""
    device, amp_dtype, use_scaler = get_amp_config()
    print(f"Smoke test on {device} (amp={amp_dtype}, max_length={cfg.max_length}, bs={cfg.batch_size}, fresh={fresh}, unfreeze={cfg.unfreeze_top_layers})")

    lengths = [len(g["input_ids"]) for g in train_packed]
    span_counts = [len(g["spans"]) for g in train_packed]
    empty_spans = sum(1 for g in train_packed for s, e in g["spans"] if e <= s)
    print(f"Packed token lengths: min={min(lengths)} p50={int(np.median(lengths))} max={max(lengths)} | empty_spans={empty_spans} | max_nodes={max(span_counts)}")
    assert empty_spans == 0, "Found empty node spans!"

    # Pick longest sequences for realistic worst-case peak VRAM stress test
    top4 = np.argsort(lengths)[-4:]
    ds = JointGraphDataset([train_packed[i] for i in top4], y_sev[top4], Y_dom[top4], Y_drv[top4])
    tok = _load_tokenizer(cfg.model_name)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=lambda b: collate_joint_batches(b, tok.pad_token_id or 0))

    model = JointModernBERTRGAT(cfg.model_name, d_model=cfg.d_model, use_grad_checkpointing=True).to(device)
    if not fresh:
        model.load_exp03_fold_weights(EXP_03_DIR / "models" / "neural_modernbert_fold0.pt")
    _init_head_priors(model, Y_dom, Y_drv, y_sev)
    model.set_trainable_backbone_layers(cfg.unfreeze_top_layers)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pos_w_dom = _compute_pos_weights(Y_dom).to(device)
    pos_w_drv = _compute_pos_weights(Y_drv).to(device)
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in next(iter(dl)).items()}

    model.train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr_bert_p2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        out = model(batch)
        loss = _compute_loss(out, batch, pos_w_dom, pos_w_drv)
    if use_scaler:
        scaler.scale(loss).backward()
    else:
        loss.backward()

    top_layer_grad = model.backbone.layers[-1].attn.Wqkv.weight.grad
    rgat_grad = model.layer1.edge_bias.grad
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

    assert top_layer_grad is not None and top_layer_grad.abs().sum().item() > 0, "No gradient reached ModernBERT!"
    assert rgat_grad is not None and rgat_grad.abs().sum().item() > 0, "No gradient reached R-GAT!"
    print(f"Smoke test PASSED | seq_len={batch['input_ids'].shape[1]} | loss={loss.item():.4f} | top_bert_grad_norm={top_layer_grad.norm().item():.4e} | rgat_grad_norm={rgat_grad.norm().item():.4e} | peak_vram={peak_gb:.2f}GB")


def train_single_fold(
    fold_idx: int,
    train_rows: List[dict],
    train_packed: List[dict],
    dev_packed: List[dict],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    y_sev: np.ndarray,
    Y_dom: np.ndarray,
    Y_drv: np.ndarray,
    cfg: TrainConfig09,
    fresh: bool = True,
    force: bool = False,
) -> Path:
    out_npz = MODELS_DIR / f"fold{fold_idx}_oof_dev.npz"
    ckpt_path = MODELS_DIR / f"joint_mb_rgat_fold{fold_idx}.pt"
    if out_npz.exists() and not force:
        print(f"Fold {fold_idx} already cached at {out_npz} (pass --force to retrain).")
        return out_npz

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device, amp_dtype, use_scaler = get_amp_config()
    set_all_seeds(cfg.seed + fold_idx)

    tr_idx, va_idx = splits[fold_idx]
    groups_tr = np.array([train_rows[i]["scenario_group"] for i in tr_idx])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=cfg.seed + fold_idx)
    sub_tr, sub_es = next(gss.split(tr_idx, groups=groups_tr))
    tr_sub_idx, es_sub_idx = tr_idx[sub_tr], tr_idx[sub_es]

    tok = _load_tokenizer(cfg.model_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    collate_fn = lambda b: collate_joint_batches(b, pad_id)

    tr_loader = DataLoader(
        JointGraphDataset([train_packed[i] for i in tr_sub_idx], y_sev[tr_sub_idx], Y_dom[tr_sub_idx], Y_drv[tr_sub_idx]),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    es_loader = DataLoader(
        JointGraphDataset([train_packed[i] for i in es_sub_idx], y_sev[es_sub_idx], Y_dom[es_sub_idx], Y_drv[es_sub_idx]),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    va_loader = DataLoader(
        JointGraphDataset([train_packed[i] for i in va_idx], y_sev[va_idx], Y_dom[va_idx], Y_drv[va_idx]),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )
    dev_loader = DataLoader(
        JointGraphDataset(dev_packed),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    mode_str = "FRESH ModernBERT" if fresh else "WARM exp03"
    print(f"\n=== Fold {fold_idx}/4 ({mode_str} | unfreeze={cfg.unfreeze_top_layers} | tr_sub={len(tr_sub_idx)}, es={len(es_sub_idx)}, oof_val={len(va_idx)}) on {device} ({amp_dtype}) ===", flush=True)
    model = JointModernBERTRGAT(cfg.model_name, d_model=cfg.d_model, use_grad_checkpointing=True).to(device)
    if not fresh:
        model.load_exp03_fold_weights(EXP_03_DIR / "models" / f"neural_modernbert_fold{fold_idx}.pt")
    _init_head_priors(model, Y_dom[tr_sub_idx], Y_drv[tr_sub_idx], y_sev[tr_sub_idx])

    pos_w_dom = _compute_pos_weights(Y_dom[tr_sub_idx]).to(device)
    pos_w_drv = _compute_pos_weights(Y_drv[tr_sub_idx]).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Phase 1: Warm up R-GAT & heads while holding ModernBERT backbone fixed
    model.set_trainable_backbone_layers(0)
    p1_params = [p for p in model.parameters() if p.requires_grad]
    opt_p1 = torch.optim.AdamW(p1_params, lr=cfg.lr_gnn_p1, weight_decay=cfg.weight_decay)
    steps_per_ep = max(1, math.ceil(len(tr_loader) / cfg.grad_accum))
    sched_p1 = get_cosine_schedule_with_warmup(opt_p1, num_warmup_steps=max(1, steps_per_ep), num_training_steps=steps_per_ep * cfg.phase1_epochs)

    best_score, best_state = _run_phase(
        model, tr_loader, es_loader, Y_dom[es_sub_idx], Y_drv[es_sub_idx], y_sev[es_sub_idx],
        pos_w_dom, pos_w_drv, opt_p1, sched_p1, scaler, cfg.phase1_epochs, cfg.grad_accum,
        device, amp_dtype, use_scaler, f"F{fold_idx} P1-RGAT", -1e9, None,
    )

    # Phase 2: Jointly fine-tune top ModernBERT layers + R-GAT end-to-end
    if best_state is not None:
        model.load_state_dict(best_state)
    model.set_trainable_backbone_layers(cfg.unfreeze_top_layers)
    bert_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    gnn_params = [p for n, p in model.named_parameters() if (not n.startswith("backbone.")) and p.requires_grad]
    opt_p2 = torch.optim.AdamW(
        [{"params": bert_params, "lr": cfg.lr_bert_p2}, {"params": gnn_params, "lr": cfg.lr_gnn_p2}],
        weight_decay=cfg.weight_decay,
    )
    sched_p2 = get_cosine_schedule_with_warmup(
        opt_p2, num_warmup_steps=max(1, steps_per_ep), num_training_steps=steps_per_ep * cfg.phase2_epochs
    )
    best_score, best_state = _run_phase(
        model, tr_loader, es_loader, Y_dom[es_sub_idx], Y_drv[es_sub_idx], y_sev[es_sub_idx],
        pos_w_dom, pos_w_drv, opt_p2, sched_p2, scaler, cfg.phase2_epochs, cfg.grad_accum,
        device, amp_dtype, use_scaler, f"F{fold_idx} P2-Joint", best_score, best_state,
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "fold": fold_idx, "model_name": cfg.model_name}, ckpt_path)

    oof_pred = predict_loader(model, va_loader, device, amp_dtype)
    dev_pred = predict_loader(model, dev_loader, device, amp_dtype)

    dom_chk = oof_pred["dom"].copy()
    dom_chk[:, 0] = 0.70 * dom_chk[:, 0] + 0.30 * (1.0 - oof_pred["rsk"])
    oof_j2a = _quick_jaccard(Y_dom[va_idx], dom_chk)
    oof_j2b = _quick_jaccard(Y_drv[va_idx], oof_pred["drv"])
    oof_mae = float(np.mean(np.abs(y_sev[va_idx] - np.round(oof_pred["sev"]))))
    print(f"-> Fold {fold_idx} OOF Val | MAE={oof_mae:.4f} J2a={oof_j2a:.4f} J2b={oof_j2b:.4f}", flush=True)

    np.savez(
        out_npz,
        va_idx=va_idx,
        oof_sev=oof_pred["sev"],
        oof_dom=oof_pred["dom"],
        oof_drv=oof_pred["drv"],
        oof_rsk=oof_pred["rsk"],
        dev_sev=dev_pred["sev"],
        dev_dom=dev_pred["dom"],
        dev_drv=dev_pred["drv"],
        dev_rsk=dev_pred["rsk"],
    )

    del model, opt_p1, opt_p2, sched_p1, sched_p2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_npz


def evaluate_all_folds(train_rows: List[dict], dev_rows: List[dict], y_sev: np.ndarray) -> None:
    """Aggregate completed fold outputs, fit OOF calibrators, and score Dev set."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    n_tr, n_dev = len(train_rows), len(dev_rows)
    oof_sev = np.zeros(n_tr, dtype=np.float32)
    oof_dom = np.zeros((n_tr, len(HARM_DOMAINS)), dtype=np.float32)
    oof_drv = np.zeros((n_tr, len(RISK_DRIVERS)), dtype=np.float32)
    oof_rsk = np.zeros(n_tr, dtype=np.float32)
    dev_sevs, dev_doms, dev_drvs, dev_rsks = [], [], [], []
    covered = np.zeros(n_tr, dtype=bool)

    for k in range(5):
        npz_path = MODELS_DIR / f"fold{k}_oof_dev.npz"
        assert npz_path.exists(), f"Missing {npz_path}; train all 5 folds first."
        d = np.load(npz_path)
        va = d["va_idx"]
        covered[va] = True
        oof_sev[va], oof_dom[va], oof_drv[va], oof_rsk[va] = d["oof_sev"], d["oof_dom"], d["oof_drv"], d["oof_rsk"]
        dev_sevs.append(d["dev_sev"])
        dev_doms.append(d["dev_dom"])
        dev_drvs.append(d["dev_drv"])
        dev_rsks.append(d["dev_rsk"])

    assert covered.all(), "Not all OOF indices covered!"
    dev_sev = np.mean(dev_sevs, axis=0)
    dev_dom = np.mean(dev_doms, axis=0)
    dev_drv = np.mean(dev_drvs, axis=0)
    dev_rsk = np.mean(dev_rsks, axis=0)

    np.savez(OUTPUT_DIR / "oof_joint_probs.npz", oof_sev=oof_sev, oof_dom=oof_dom, oof_drv=oof_drv, oof_rsk=oof_rsk)
    np.savez(OUTPUT_DIR / "dev_joint_probs.npz", dev_sev=dev_sev, dev_dom=dev_dom, dev_drv=dev_drv, dev_rsk=dev_rsk)

    jd3 = _load_mod("exp03_jd_09", EXP_03_DIR / "jaccard_decoder.py")
    best_wr = 0.35
    best_j = -1.0
    for wr in (0.0, 0.2, 0.35, 0.5):
        cand = oof_dom.copy()
        cand[:, 0] = (1.0 - wr) * cand[:, 0] + wr * (1.0 - oof_rsk)
        dec_c = jd3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(cand, [r["risk_domains"] for r in train_rows])
        pr_c = dec_c.predict(cand)
        sc = float(np.mean([len(set(p) & set(r["risk_domains"])) / len(set(p) | set(r["risk_domains"])) for p, r in zip(pr_c, train_rows)]))
        if sc > best_j:
            best_j = sc
            best_wr = wr

    oof_dom[:, 0] = (1.0 - best_wr) * oof_dom[:, 0] + best_wr * (1.0 - oof_rsk)
    dev_dom[:, 0] = (1.0 - best_wr) * dev_dom[:, 0] + best_wr * (1.0 - dev_rsk)

    dom_dec = jd3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_dom, [r["risk_domains"] for r in train_rows])
    drv_dec = jd3.ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(oof_drv, [r["risk_drivers"] for r in train_rows])
    sev_cal = jd3.OrdinalSeverityCalibrator().fit(oof_sev, y_sev)

    pred_oof_s, pred_oof_d, pred_oof_r = sev_cal.predict(oof_sev), dom_dec.predict(oof_dom), drv_dec.predict(oof_drv)
    pred_dev_s, pred_dev_d, pred_dev_r = sev_cal.predict(dev_sev), dom_dec.predict(dev_dom), drv_dec.predict(dev_drv)

    def _report(tag: str, rows: List[dict], ps, pd, pr):
        n = len(rows)
        mae = sum(abs(int(r["risk_severity"]) - int(s)) for r, s in zip(rows, ps)) / n
        j2a = sum(len(set(r["risk_domains"]) & set(d)) / len(set(r["risk_domains"]) | set(d)) for r, d in zip(rows, pd)) / n
        j2b = sum(len(set(r["risk_drivers"]) & set(v)) / len(set(r["risk_drivers"]) | set(v)) for r, v in zip(rows, pr)) / n
        nmh = "No Material Harm"
        fs = sum((nmh in d) and (nmh not in r["risk_domains"]) for r, d in zip(rows, pd))
        fr = sum((nmh not in d) and (nmh in r["risk_domains"]) for r, d in zip(rows, pd))
        exact = sum(set(r["risk_domains"]) == set(d) for r, d in zip(rows, pd))
        miss2 = sum((nmh not in d) and set(d) < set(r["risk_domains"]) for r, d in zip(rows, pd))
        over2 = sum((nmh not in d) and (nmh not in r["risk_domains"]) and set(r["risk_domains"]) < set(d) for r, d in zip(rows, pd))
        tp = sum((nmh in r["risk_domains"]) and (nmh in d) for r, d in zip(rows, pd))
        f1 = (2 * tp) / max(1, 2 * tp + fs + fr)
        print(f"{tag:18s} | MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f} | exact={exact}/{n} fs={fs} fr={fr} miss2={miss2} over2={over2}")
        return {"mae": mae, "j2a": j2a, "j2b": j2b, "nmh_f1": f1, "exact": exact, "fs": fs, "fr": fr}

    print("\n" + "=" * 74)
    print(f"EXPERIMENT 09: JOINT MODERNBERT + PROVENANCE R-GAT (w_rsk={best_wr})")
    print("=" * 74)
    oof_stats = _report("OOF exp09 (N=568)", train_rows, pred_oof_s, pred_oof_d, pred_oof_r)
    dev_stats = _report("DEV exp09 (N=143)", dev_rows, pred_dev_s, pred_dev_d, pred_dev_r)

    metrics_mod = _load_mod("starter_metrics_09", STARTER_KIT_DIR / "metrics.py")
    sub_rows = []
    for r, s, d, rv in zip(dev_rows, pred_dev_s, pred_dev_d, pred_dev_r):
        ex_id, s_val = r["example_id"], int(s)
        metrics_mod.validate_value(s_val, "1", ex_id)
        metrics_mod.validate_value(d, "2a", ex_id)
        metrics_mod.validate_value(rv, "2b", ex_id)
        sub_rows.append({"example_id": ex_id, "risk_severity": s_val, "risk_domains": d, "risk_drivers": rv})

    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sub_rows)
    pred_path = OUTPUT_DIR / "predictions.jsonl"
    zip_path = OUTPUT_DIR / "submission.zip"
    pred_path.write_text(payload, encoding="utf-8")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))

    (OUTPUT_DIR / "benchmark_results.json").write_text(
        json.dumps({"w_rsk": best_wr, "oof": oof_stats, "dev": dev_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved validated submission -> {zip_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 09 Joint ModernBERT + R-GAT Trainer")
    parser.add_argument("--fold", type=int, default=-1, help="Train a single fold (0..4)")
    parser.add_argument("--smoke_test", action="store_true", help="Run 1-batch VRAM and gradient audit")
    parser.add_argument("--eval_all", action="store_true", help="Evaluate and package all 5 folds")
    parser.add_argument("--warm", action="store_true", help="Warm-start ModernBERT from exp03 checkpoints instead of fresh")
    parser.add_argument("--p1_epochs", type=int, default=2)
    parser.add_argument("--p2_epochs", type=int, default=6)
    parser.add_argument("--unfreeze_layers", type=int, default=22)
    parser.add_argument("--lr_bert", type=float, default=3.5e-5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configure_cuda_env()
    cfg = TrainConfig09(
        phase1_epochs=args.p1_epochs,
        phase2_epochs=args.p2_epochs,
        unfreeze_top_layers=args.unfreeze_layers,
        lr_bert_p2=args.lr_bert,
    )
    fresh = not args.warm

    train_rows, dev_rows, splits, y_sev, Y_dom, Y_drv = load_exp03_aligned_splits()
    if args.eval_all and args.fold < 0 and not args.smoke_test:
        evaluate_all_folds(train_rows, dev_rows, y_sev)
        return

    tok = _load_tokenizer(cfg.model_name)
    train_graphs = build_provenance_graphs(train_rows)
    dev_graphs = build_provenance_graphs(dev_rows)
    train_packed = [pack_graph_tokens(g, tok, max_length=cfg.max_length) for g in train_graphs]
    dev_packed = [pack_graph_tokens(g, tok, max_length=cfg.max_length) for g in dev_graphs]

    if args.smoke_test:
        run_smoke_test(train_packed, y_sev, Y_dom, Y_drv, cfg, fresh=fresh)
        return

    assert 0 <= args.fold < 5, "Specify --fold 0..4, --smoke_test, or --eval_all"
    train_single_fold(args.fold, train_rows, train_packed, dev_packed, splits, y_sev, Y_dom, Y_drv, cfg, fresh=fresh, force=args.force)


if __name__ == "__main__":
    main()
