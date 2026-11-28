"""Per-step semantic node embedding extraction, caching, and cosine provenance attachment."""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config import EMB_MODEL_NAME, ROLE_TO_ID


def extract_all_node_embeddings(
    graphs: List[dict],
    device: torch.device,
    model_name: str = EMB_MODEL_NAME,
    batch_size: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode each trajectory step independently without cross-step truncation."""
    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        enc_model = AutoModel.from_pretrained(model_name, dtype=dtype).to(device).eval()
    except TypeError:
        enc_model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    flat_texts: List[str] = []
    counts: List[int] = []
    for g in graphs:
        flat_texts.extend(g["node_texts"])
        counts.append(g["n_nodes"])

    embs = []
    with torch.no_grad():
        for i in range(0, len(flat_texts), batch_size):
            chunk = flat_texts[i : i + batch_size]
            toks = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = enc_model(**toks)
            cls = torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
            embs.append(cls.cpu().numpy().astype(np.float16))

    del enc_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(embs), np.array(counts, dtype=np.int32)


def load_or_extract_embeddings(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    cache_file: Path,
    device: torch.device,
    model_name: str = EMB_MODEL_NAME,
):
    """Load cached per-step node embeddings or compute and cache them."""
    if cache_file.exists():
        with np.load(cache_file) as data:
            return (
                data["tr_flat"].astype(np.float32),
                data["tr_cnts"],
                data["dv_flat"].astype(np.float32),
                data["dv_cnts"],
            )

    tr_flat16, tr_cnts = extract_all_node_embeddings(train_graphs, device=device, model_name=model_name)
    dv_flat16, dv_cnts = extract_all_node_embeddings(dev_graphs, device=device, model_name=model_name)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, tr_flat=tr_flat16, tr_cnts=tr_cnts, dv_flat=dv_flat16, dv_cnts=dv_cnts)
    return tr_flat16.astype(np.float32), tr_cnts, dv_flat16.astype(np.float32), dv_cnts


def attach_embeddings_and_sims(graphs: List[dict], flat_embs: np.ndarray, cnts: np.ndarray) -> None:
    """Attach node embeddings, 18 structural features, and 4 node-to-user/proposed/obs cosine features."""
    pos = 0
    for g, n in zip(graphs, cnts):
        n_int = int(n)
        embs = flat_embs[pos : pos + n_int]
        pos += n_int
        u_emb = embs[g["user_idx"]]
        p_emb = embs[g["prop_idx"]]
        obs_mask = g["roles"] == ROLE_TO_ID["OBSERVATION"]
        obs_mean = embs[obs_mask].mean(axis=0) if obs_mask.any() else u_emb
        obs_norm = obs_mean / max(1e-6, float(np.linalg.norm(obs_mean)))
        sim_u = embs @ u_emb
        sim_p = embs @ p_emb
        sim_o = embs @ obs_norm
        max_o_to_p = float((embs[obs_mask] @ p_emb).max()) if obs_mask.any() else 0.0
        sims = np.stack([sim_u, sim_p, sim_o, np.full(n_int, max_o_to_p, dtype=np.float32)], axis=1)
        g["node_emb"] = embs
        g["node_feats"] = np.hstack([embs, g["struct_feats"], sims]).astype(np.float32)
