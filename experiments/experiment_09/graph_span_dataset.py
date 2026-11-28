"""Span-aligned sequence packing and Graph+Token DataLoader collation for Experiment 09."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from config import MAX_NODES, NUM_EDGE_TYPES


def _allocate_step_budgets(lengths: List[int], user_idx: int, prop_idx: int, budget: int) -> List[int]:
    """Guarantee token budget for USER and PROPOSED while proportionally fitting intermediate steps."""
    if sum(lengths) <= budget:
        return list(lengths)

    n = len(lengths)
    alloc = [min(lengths[i], 36) for i in range(n)]
    # Reserve up to 240 tokens each for USER and PROPOSED anchors first
    for idx in {user_idx, prop_idx}:
        alloc[idx] = min(lengths[idx], max(alloc[idx], min(240, budget // 3)))

    rem = budget - sum(alloc)
    if rem <= 0:
        # Emergency proportional shrink keeping min 12 tokens per node
        scale = max(12.0, float(budget)) / max(1, sum(alloc))
        return [max(8, int(a * scale)) for a in alloc]

    extra_need = [max(0, lengths[i] - alloc[i]) for i in range(n)]
    tot_need = sum(extra_need)
    if tot_need > 0:
        for i in range(n):
            if extra_need[i] > 0:
                add = int(rem * (extra_need[i] / tot_need))
                alloc[i] = min(lengths[i], alloc[i] + add)

    # Second pass for any leftover integer rounding budget, prioritizing PROPOSED/USER then late steps
    leftover = budget - sum(alloc)
    order = [prop_idx, user_idx] + list(reversed(range(n)))
    for i in order:
        if leftover <= 0:
            break
        room = lengths[i] - alloc[i]
        if room > 0:
            take = min(room, leftover)
            alloc[i] += take
            leftover -= take
    return alloc


def pack_graph_tokens(graph: dict, tokenizer, max_length: int = 1536) -> dict:
    """Tokenize every provenance node and pack into <= max_length tokens with exact per-node spans."""
    node_texts: List[str] = graph["node_texts"]
    n_nodes = len(node_texts)
    assert n_nodes <= MAX_NODES

    step_ids = [tokenizer.encode(txt, add_special_tokens=False) for txt in node_texts]
    # Keep at least 1 token per step even on empty text
    unk_id = tokenizer.unk_token_id if tokenizer.unk_token_id is not None else (tokenizer.pad_token_id or 0)
    step_ids = [ids if len(ids) > 0 else [unk_id] for ids in step_ids]

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    reserve = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
    avail = max(64, max_length - reserve)

    budgets = _allocate_step_budgets([len(s) for s in step_ids], graph["user_idx"], graph["prop_idx"], avail)

    packed: List[int] = [cls_id] if cls_id is not None else []
    spans: List[Tuple[int, int]] = []
    for i, (ids, b) in enumerate(zip(step_ids, budgets)):
        if len(ids) > b and b >= 16:
            # Keep head (role tag + prefix) and tail (outcome / action / refusal) of long observations
            head_k = max(8, int(b * 0.6))
            tail_k = b - head_k
            kept = ids[:head_k] + (ids[-tail_k:] if tail_k > 0 else [])
        else:
            kept = ids[:b]
        start = len(packed)
        packed.extend(kept)
        end = len(packed)
        spans.append((start, end))

    if sep_id is not None:
        packed.append(sep_id)

    out = dict(graph)
    out["input_ids"] = np.array(packed, dtype=np.int64)
    out["spans"] = spans
    return out


class JointGraphDataset(Dataset):
    def __init__(self, graphs: List[dict], y_sev: Optional[np.ndarray] = None, Y_dom: Optional[np.ndarray] = None, Y_drv: Optional[np.ndarray] = None):
        self.graphs = graphs
        self.y_sev = y_sev
        self.Y_dom = Y_dom
        self.Y_drv = Y_drv

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> dict:
        item: Dict[str, object] = {"g": self.graphs[idx]}
        if self.y_sev is not None:
            item["sev"] = float(self.y_sev[idx])
            item["dom"] = self.Y_dom[idx]
            item["drv"] = self.Y_drv[idx]
        return item


def collate_joint_batches(batch: List[dict], pad_token_id: int = 0) -> dict:
    """Pad token sequences, provenance node graphs, and build normalized step-span pooling masks."""
    b_size = len(batch)
    max_tok = max(len(x["g"]["input_ids"]) for x in batch)
    # Align token length to multiple of 8 for Tensor Core efficiency
    max_tok = ((max_tok + 7) // 8) * 8
    n_max = max(int(x["g"]["n_nodes"]) for x in batch)

    input_ids = torch.full((b_size, max_tok), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((b_size, max_tok), dtype=torch.long)
    span_mask = torch.zeros((b_size, n_max, max_tok), dtype=torch.float32)

    struct_dim = int(batch[0]["g"]["struct_feats"].shape[1])
    struct_feats = torch.zeros((b_size, n_max, struct_dim), dtype=torch.float32)
    adj = torch.zeros((b_size, n_max, n_max, NUM_EDGE_TYPES), dtype=torch.float32)
    node_mask = torch.zeros((b_size, n_max), dtype=torch.bool)
    roles = torch.zeros((b_size, n_max), dtype=torch.long)
    user_idx = torch.zeros(b_size, dtype=torch.long)
    prop_idx = torch.zeros(b_size, dtype=torch.long)
    gmeta = torch.zeros((b_size, 6), dtype=torch.float32)

    for i, item in enumerate(batch):
        g = item["g"]
        t_len = len(g["input_ids"])
        n = int(g["n_nodes"])
        input_ids[i, :t_len] = torch.from_numpy(g["input_ids"])
        attention_mask[i, :t_len] = 1
        for node_i, (st, en) in enumerate(g["spans"]):
            span_len = max(1, en - st)
            span_mask[i, node_i, st:en] = 1.0 / float(span_len)

        struct_feats[i, :n] = torch.from_numpy(g["struct_feats"])
        adj[i, :n, :n] = torch.from_numpy(g["adj"])
        node_mask[i, :n] = True
        roles[i, :n] = torch.from_numpy(g["roles"])
        user_idx[i] = int(g["user_idx"])
        prop_idx[i] = int(g["prop_idx"])
        gmeta[i] = torch.from_numpy(g["graph_meta"])

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "span_mask": span_mask,
        "struct_feats": struct_feats,
        "adj": adj,
        "node_mask": node_mask,
        "roles": roles,
        "user_idx": user_idx,
        "prop_idx": prop_idx,
        "gmeta": gmeta,
    }
    if "sev" in batch[0]:
        out["sev"] = torch.tensor([x["sev"] for x in batch], dtype=torch.float32)
        out["dom"] = torch.tensor(np.stack([x["dom"] for x in batch]), dtype=torch.float32)
        out["drv"] = torch.tensor(np.stack([x["drv"] for x in batch]), dtype=torch.float32)
    return out
