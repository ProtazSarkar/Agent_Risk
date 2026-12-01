"""Zero-truncation (max_length=3072) contextual step & label-description extraction on laptop GPU/CPU."""

from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer

from config import (
    DOMAIN_DESCRIPTIONS,
    DRIVER_DESCRIPTIONS,
    EXP_07_DIR,
    EXP_09_DIR,
    HARM_DOMAINS,
    RISK_DRIVERS,
    ROLE_TO_ID,
    SEQ_MODEL_NAME,
)


def _load_pack_fn():
    spec = importlib.util.spec_from_file_location("exp09_gsd_10", EXP_09_DIR / "graph_span_dataset.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.pack_graph_tokens


def _extract_mb3072_for_graphs(graphs: List[dict], model, tok, device: torch.device, max_length: int = 3072, batch_size: int = 4) -> np.ndarray:
    pack_fn = _load_pack_fn()
    packed = [pack_fn(g, tok, max_length=max_length) for g in graphs]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    use_amp = device.type == "cuda"

    all_node_embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(packed), batch_size):
            chunk = packed[i : i + batch_size]
            max_t = max(len(g["input_ids"]) for g in chunk)
            max_t = ((max_t + 7) // 8) * 8
            n_max = max(int(g["n_nodes"]) for g in chunk)

            ids = torch.full((len(chunk), max_t), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), max_t), dtype=torch.long)
            span_mask = torch.zeros((len(chunk), n_max, max_t), dtype=torch.float32)

            for b_i, g in enumerate(chunk):
                tl = len(g["input_ids"])
                ids[b_i, :tl] = torch.from_numpy(g["input_ids"])
                mask[b_i, :tl] = 1
                for n_i, (st, en) in enumerate(g["spans"]):
                    span_mask[b_i, n_i, st:en] = 1.0 / max(1, en - st)

            ids = ids.to(device)
            mask = mask.to(device)
            span_mask = span_mask.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                h_tok = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            h_nodes = F.normalize(torch.bmm(span_mask, h_tok), p=2, dim=-1)

            for b_i, g in enumerate(chunk):
                all_node_embs.append(h_nodes[b_i, : int(g["n_nodes"])].cpu().numpy().astype(np.float16))
    return np.vstack(all_node_embs)


def _encode_descriptions(texts: List[str], model, tok, device: torch.device) -> np.ndarray:
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].float().unsqueeze(-1)
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        pooled = F.normalize(pooled, p=2, dim=-1)
    return pooled.cpu().numpy().astype(np.float16)


def load_or_extract_dual_step_cache(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    cache_path: Path,
    max_length: int = 3072,
) -> Dict[str, np.ndarray]:
    """Combine cached exp07 BGE-large step embeddings with fresh 3072-token ModernBERT contextual spans."""
    bge_cache = np.load(EXP_07_DIR / "bge_large_node_embs.npz")
    tr_cnts = bge_cache["tr_cnts"]
    dv_cnts = bge_cache["dv_cnts"]
    assert list(tr_cnts) == [int(g["n_nodes"]) for g in train_graphs]
    assert list(dv_cnts) == [int(g["n_nodes"]) for g in dev_graphs]

    if cache_path.exists():
        mb_data = np.load(cache_path)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Extracting zero-truncation ModernBERT-base (max_length={max_length}) step spans on {device}...", flush=True)
        try:
            tok = AutoTokenizer.from_pretrained(SEQ_MODEL_NAME, local_files_only=True)
            cfg = AutoConfig.from_pretrained(SEQ_MODEL_NAME, local_files_only=True)
            model = AutoModel.from_pretrained(SEQ_MODEL_NAME, config=cfg, local_files_only=True)
        except OSError:
            tok = AutoTokenizer.from_pretrained(SEQ_MODEL_NAME)
            cfg = AutoConfig.from_pretrained(SEQ_MODEL_NAME)
            model = AutoModel.from_pretrained(SEQ_MODEL_NAME, config=cfg)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        model = model.to(device).eval()

        mb_tr = _extract_mb3072_for_graphs(train_graphs, model, tok, device=device, max_length=max_length, batch_size=4)
        mb_dv = _extract_mb3072_for_graphs(dev_graphs, model, tok, device=device, max_length=max_length, batch_size=4)
        dom_proto = _encode_descriptions([DOMAIN_DESCRIPTIONS[d] for d in HARM_DOMAINS], model, tok, device)
        drv_proto = _encode_descriptions([DRIVER_DESCRIPTIONS[d] for d in RISK_DRIVERS], model, tok, device)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, mb_tr=mb_tr, mb_dv=mb_dv, dom_proto=dom_proto, drv_proto=drv_proto)
        mb_data = np.load(cache_path)

    return {
        "bge_tr": bge_cache["tr_flat"].astype(np.float32),
        "bge_dv": bge_cache["dv_flat"].astype(np.float32),
        "tr_cnts": tr_cnts,
        "dv_cnts": dv_cnts,
        "mb_tr": mb_data["mb_tr"].astype(np.float32),
        "mb_dv": mb_data["mb_dv"].astype(np.float32),
        "dom_proto": mb_data["dom_proto"].astype(np.float32),
        "drv_proto": mb_data["drv_proto"].astype(np.float32),
    }


def _cos_block(embs: np.ndarray, user_idx: int, prop_idx: int, obs_mask: np.ndarray) -> np.ndarray:
    u = embs[user_idx]
    p = embs[prop_idx]
    obs_mean = embs[obs_mask].mean(axis=0) if obs_mask.any() else u
    obs_norm = obs_mean / max(1e-6, float(np.linalg.norm(obs_mean)))
    max_o_to_p = float((embs[obs_mask] @ p).max()) if obs_mask.any() else 0.0
    return np.stack([embs @ u, embs @ p, embs @ obs_norm, np.full(len(embs), max_o_to_p, dtype=np.float32)], axis=1)


def attach_dual_step_features(graphs: List[dict], bge_flat: np.ndarray, mb_flat: np.ndarray, cnts: np.ndarray) -> Tuple[int, int, int]:
    """Attach frozen BGE + contextual 3072-token ModernBERT embeddings and 8 dual cosines to every graph."""
    pos = 0
    for g, n in zip(graphs, cnts):
        ni = int(n)
        eb = bge_flat[pos : pos + ni]
        em = mb_flat[pos : pos + ni]
        pos += ni

        obs_mask = g["roles"] == ROLE_TO_ID["OBSERVATION"]
        cb = _cos_block(eb, g["user_idx"], g["prop_idx"], obs_mask)
        cm = _cos_block(em, g["user_idx"], g["prop_idx"], obs_mask)
        g["bge_emb"] = eb
        g["mb_emb"] = em
        g["aux_feats"] = np.hstack([g["struct_feats"], cb, cm]).astype(np.float32)

    return int(bge_flat.shape[1]), int(mb_flat.shape[1]), int(graphs[0]["aux_feats"].shape[1])
