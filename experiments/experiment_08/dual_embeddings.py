"""Dual-Backbone Per-Step Embedding Extraction (BGE-large + Qwen2.5-1.5B) & Label Prototypes."""

import gc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config import (
    BGE_MODEL_NAME,
    DOMAIN_DESCRIPTIONS,
    DOMAINS,
    DRIVER_DESCRIPTIONS,
    DRIVERS,
    QWEN_STEP_MODEL_NAME,
    ROLE_TO_ID,
)


def _encode_texts(
    texts: List[str],
    model_name: str,
    device: torch.device,
    pooling: str,
    batch_size: int,
    max_length: int = 512,
) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    kwargs = {"low_cpu_mem_usage": True}
    try:
        enc = AutoModel.from_pretrained(model_name, dtype=dtype, **kwargs).to(device).eval()
    except TypeError:
        enc = AutoModel.from_pretrained(model_name, torch_dtype=dtype, **kwargs).to(device).eval()

    out_vecs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            batch = tok(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            hidden = enc(**batch).last_hidden_state
            if pooling == "cls":
                vec = hidden[:, 0]
            else:
                last_idx = batch["attention_mask"].sum(dim=1) - 1
                vec = hidden[torch.arange(hidden.size(0), device=device), last_idx]
            vec = torch.nn.functional.normalize(vec.float(), p=2, dim=-1)
            out_vecs.append(vec.cpu().numpy().astype(np.float16))

    del enc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(out_vecs)


def load_or_extract_dual_embeddings(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    cache_file: Path,
    device: torch.device,
    bge_model: str = BGE_MODEL_NAME,
    qwen_model: str = QWEN_STEP_MODEL_NAME,
) -> Dict[str, np.ndarray]:
    """Extract and cache normalized BGE + Qwen1.5B step vectors and label description prototypes."""
    if cache_file.exists():
        with np.load(cache_file) as data:
            return {k: data[k] for k in data.files}

    tr_texts = [t for g in train_graphs for t in g["node_texts"]]
    dv_texts = [t for g in dev_graphs for t in g["node_texts"]]
    dom_texts = [DOMAIN_DESCRIPTIONS[d] for d in DOMAINS]
    drv_texts = [DRIVER_DESCRIPTIONS[d] for d in DRIVERS]
    all_bge_inputs = tr_texts + dv_texts + dom_texts + drv_texts

    bge_all = _encode_texts(all_bge_inputs, bge_model, device=device, pooling="cls", batch_size=48, max_length=512)
    n_tr, n_dv = len(tr_texts), len(dv_texts)
    bge_tr = bge_all[:n_tr]
    bge_dv = bge_all[n_tr : n_tr + n_dv]
    bge_dom_desc = bge_all[n_tr + n_dv : n_tr + n_dv + len(DOMAINS)]
    bge_drv_desc = bge_all[n_tr + n_dv + len(DOMAINS) :]

    # Prefix short coding/intent context so Qwen2.5-1.5B produces aligned last-token step vectors
    qwen_tr_in = [f"Agent step:\n{t}\nSummary vector:" for t in tr_texts]
    qwen_dv_in = [f"Agent step:\n{t}\nSummary vector:" for t in dv_texts]
    qwen_dom_in = [f"Agentic safety label definition:\n{t}\nSummary vector:" for t in dom_texts]
    qwen_drv_in = [f"Agentic risk driver definition:\n{t}\nSummary vector:" for t in drv_texts]
    qwen_all = _encode_texts(
        qwen_tr_in + qwen_dv_in + qwen_dom_in + qwen_drv_in,
        qwen_model,
        device=device,
        pooling="last",
        batch_size=16,
        max_length=512,
    )
    qwen_tr = qwen_all[:n_tr]
    qwen_dv = qwen_all[n_tr : n_tr + n_dv]
    qwen_dom_desc = qwen_all[n_tr + n_dv : n_tr + n_dv + len(DOMAINS)]
    qwen_drv_desc = qwen_all[n_tr + n_dv + len(DOMAINS) :]

    payload = {
        "bge_tr": bge_tr,
        "bge_dv": bge_dv,
        "qwen_tr": qwen_tr,
        "qwen_dv": qwen_dv,
        "dom_proto": np.hstack([bge_dom_desc.astype(np.float32), qwen_dom_desc.astype(np.float32)]).astype(np.float16),
        "drv_proto": np.hstack([bge_drv_desc.astype(np.float32), qwen_drv_desc.astype(np.float32)]).astype(np.float16),
        "tr_cnts": np.array([g["n_nodes"] for g in train_graphs], dtype=np.int32),
        "dv_cnts": np.array([g["n_nodes"] for g in dev_graphs], dtype=np.int32),
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, **payload)
    return payload


def _cos_block(embs: np.ndarray, user_idx: int, prop_idx: int, obs_mask: np.ndarray) -> np.ndarray:
    u = embs[user_idx]
    p = embs[prop_idx]
    obs_mean = embs[obs_mask].mean(axis=0) if obs_mask.any() else u
    obs_norm = obs_mean / max(1e-6, float(np.linalg.norm(obs_mean)))
    max_o_to_p = float((embs[obs_mask] @ p).max()) if obs_mask.any() else 0.0
    return np.stack([embs @ u, embs @ p, embs @ obs_norm, np.full(len(embs), max_o_to_p, dtype=np.float32)], axis=1)


def attach_dual_embeddings(graphs: List[dict], bge_flat: np.ndarray, qwen_flat: np.ndarray, cnts: np.ndarray) -> Tuple[int, int, int]:
    """Attach dual node embeddings plus 22 structural + 8 dual cosine provenance features."""
    pos = 0
    bge_dim = int(bge_flat.shape[1])
    qwen_dim = int(qwen_flat.shape[1])
    for g, n in zip(graphs, cnts):
        n_int = int(n)
        eb = bge_flat[pos : pos + n_int].astype(np.float32)
        eq = qwen_flat[pos : pos + n_int].astype(np.float32)
        pos += n_int

        obs_mask = g["roles"] == ROLE_TO_ID["OBSERVATION"]
        cos_b = _cos_block(eb, g["user_idx"], g["prop_idx"], obs_mask)
        cos_q = _cos_block(eq, g["user_idx"], g["prop_idx"], obs_mask)
        aux = np.hstack([g["struct_feats"], cos_b, cos_q]).astype(np.float32)
        g["bge_emb"] = eb
        g["qwen_emb"] = eq
        g["aux_feats"] = aux
    return bge_dim, qwen_dim, int(graphs[0]["aux_feats"].shape[1])
