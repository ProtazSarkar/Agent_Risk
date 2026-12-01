"""Lightweight Dual-Step Cross-Attention + Provenance R-GAT + Soft-Jaccard Network (<0.6 GB VRAM)."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from config import HARM_DOMAINS, NUM_EDGE_TYPES, RISK_DRIVERS, ROLE_TO_ID, set_all_seeds


class DualStepGraphDataset(Dataset):
    def __init__(self, graphs: List[dict], views: List[dict], y_sev=None, Y_dom=None, Y_drv=None):
        self.graphs = graphs
        self.views = views
        self.y_sev = y_sev
        self.Y_dom = Y_dom
        self.Y_drv = Y_drv

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> dict:
        item: Dict[str, object] = {"g": self.graphs[idx], "s": self.views[idx]["struct"]}
        if self.y_sev is not None:
            item["sev"] = float(self.y_sev[idx])
            item["dom"] = self.Y_dom[idx]
            item["drv"] = self.Y_drv[idx]
        return item


def collate_dual_steps(batch: List[dict]) -> dict:
    b_size = len(batch)
    n_max = max(int(x["g"]["n_nodes"]) for x in batch)
    b_dim = batch[0]["g"]["bge_emb"].shape[1]
    m_dim = batch[0]["g"]["mb_emb"].shape[1]
    a_dim = batch[0]["g"]["aux_feats"].shape[1]
    s_dim = len(batch[0]["s"])

    bge = torch.zeros((b_size, n_max, b_dim), dtype=torch.float32)
    mb = torch.zeros((b_size, n_max, m_dim), dtype=torch.float32)
    aux = torch.zeros((b_size, n_max, a_dim), dtype=torch.float32)
    adj = torch.zeros((b_size, n_max, n_max, NUM_EDGE_TYPES), dtype=torch.float32)
    node_mask = torch.zeros((b_size, n_max), dtype=torch.bool)
    roles = torch.zeros((b_size, n_max), dtype=torch.long)
    user_idx = torch.zeros(b_size, dtype=torch.long)
    prop_idx = torch.zeros(b_size, dtype=torch.long)
    gstruct = torch.zeros((b_size, s_dim), dtype=torch.float32)

    for i, item in enumerate(batch):
        g = item["g"]
        n = int(g["n_nodes"])
        bge[i, :n] = torch.from_numpy(g["bge_emb"])
        mb[i, :n] = torch.from_numpy(g["mb_emb"])
        aux[i, :n] = torch.from_numpy(g["aux_feats"])
        adj[i, :n, :n] = torch.from_numpy(g["adj"])
        node_mask[i, :n] = True
        roles[i, :n] = torch.from_numpy(g["roles"])
        user_idx[i] = int(g["user_idx"])
        prop_idx[i] = int(g["prop_idx"])
        gstruct[i] = torch.from_numpy(item["s"])

    out = {
        "bge": bge,
        "mb": mb,
        "aux": aux,
        "adj": adj,
        "node_mask": node_mask,
        "roles": roles,
        "user_idx": user_idx,
        "prop_idx": prop_idx,
        "gstruct": gstruct,
    }
    if "sev" in batch[0]:
        out["sev"] = torch.tensor([x["sev"] for x in batch], dtype=torch.float32)
        out["dom"] = torch.tensor(np.stack([x["dom"] for x in batch]), dtype=torch.float32)
        out["drv"] = torch.tensor(np.stack([x["drv"] for x in batch]), dtype=torch.float32)
    return out


class RelationalStepLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_edge_types: int, dropout: float = 0.25):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Parameter(torch.zeros(n_edge_types, n_heads))
        self.edge_val = nn.Linear(n_edge_types, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor, edge_drop: float = 0.1) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape
        if self.training and edge_drop > 0.0:
            keep = (torch.rand(bsz, n_nodes, n_nodes, adj.size(-1), device=h.device) > edge_drop).float()
            keep[..., 2] = 1.0
            keep[..., 6] = 1.0
            adj = adj * keep

        q = self.q_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        adj_ij = adj.permute(0, 2, 1, 3)
        e_bias = torch.einsum("bije,eh->bhij", adj_ij, self.edge_bias)
        mask = (adj_ij.sum(dim=-1) > 0).unsqueeze(1) & node_mask.unsqueeze(1).unsqueeze(2)
        logits = (logits + e_bias).masked_fill(~mask, -1e9)
        attn = self.drop(torch.softmax(logits, dim=-1))

        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)
        agg = agg + self.edge_val(torch.einsum("bhij,bije->bie", attn, adj_ij))
        h = self.norm1(h + self.out_proj(agg))
        return self.norm2(h + self.ffn(h))


class LabelAwareHead(nn.Module):
    """Combines linear logits with scaled cosine alignment to semantic label descriptions."""

    def __init__(self, d_in: int, proto_embs: torch.Tensor):
        super().__init__()
        self.register_buffer("proto_embs", F.normalize(proto_embs.float(), p=2, dim=-1))
        self.linear = nn.Linear(d_in, proto_embs.size(0))
        self.proj = nn.Linear(d_in, proto_embs.size(1))
        self.scale = nn.Parameter(torch.tensor(4.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_p = F.normalize(self.proj(z), p=2, dim=-1)
        return self.linear(z) + self.scale * torch.matmul(z_p, self.proto_embs.t())


class ProvenanceDualStepNet(nn.Module):
    def __init__(self, bge_dim: int, mb_dim: int, aux_dim: int, struct_dim: int, dom_proto: torch.Tensor, drv_proto: torch.Tensor, d_model: int = 256):
        super().__init__()
        self.bge_proj = nn.Sequential(nn.Linear(bge_dim, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.25))
        self.mb_proj = nn.Sequential(nn.Linear(mb_dim, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.25))
        self.aux_proj = nn.Sequential(nn.Linear(aux_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.fuse_in = nn.Sequential(nn.Linear(384, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.25))

        self.role_emb = nn.Embedding(5, d_model)
        self.rgat1 = RelationalStepLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.rgat2 = RelationalStepLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.obs_attn = nn.Linear(d_model * 2, 1)
        self.gstruct_proj = nn.Sequential(nn.Linear(struct_dim, 64), nn.LayerNorm(64), nn.GELU())

        readout_dim = d_model * 5 + mb_dim + 64
        self.readout = nn.Sequential(
            nn.Linear(readout_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.risky_head = nn.Linear(d_model, 1)
        self.sev_ord_head = nn.Linear(d_model, 4)
        self.sev_scalar_head = nn.Linear(d_model, 1)
        self.dom_head = LabelAwareHead(d_model, dom_proto)
        self.drv_head = LabelAwareHead(d_model, drv_proto)

    def forward(self, batch: dict):
        hb = self.bge_proj(batch["bge"])
        hm = self.mb_proj(batch["mb"])
        ha = self.aux_proj(batch["aux"])
        h = self.fuse_in(torch.cat([hb, hm, ha], dim=-1)) + 0.25 * self.role_emb(batch["roles"])
        h = self.rgat1(h, batch["adj"], batch["node_mask"])
        h = self.rgat2(h, batch["adj"], batch["node_mask"])

        br = torch.arange(h.size(0), device=h.device)
        ui, pi = batch["user_idx"], batch["prop_idx"]
        h_p, h_u = h[br, pi], h[br, ui]
        raw_p_mb = batch["mb"][br, pi]

        obs_mask = (batch["roles"] == ROLE_TO_ID["OBSERVATION"]) & batch["node_mask"]
        has_obs = obs_mask.any(dim=1)
        scores = self.obs_attn(torch.cat([h_p.unsqueeze(1).expand_as(h), h], dim=-1)).squeeze(-1).masked_fill(~obs_mask, -1e9)
        w = torch.where(has_obs.unsqueeze(1), F.softmax(scores, dim=-1), torch.zeros_like(scores))
        h_obs = torch.bmm(w.unsqueeze(1), h).squeeze(1)

        gs = self.gstruct_proj(batch["gstruct"])
        z = self.readout(torch.cat([h_p, h_u, h_p - h_u, h_p * h_u, h_obs, raw_p_mb, gs], dim=-1))
        return {
            "rsk": self.risky_head(z).squeeze(-1),
            "dom": self.dom_head(z),
            "drv": self.drv_head(z),
            "sev_ord": self.sev_ord_head(z),
            "sev_sc": self.sev_scalar_head(z).squeeze(-1),
        }


def _soft_jaccard_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1) - inter
    return (1.0 - (inter + 1e-4) / (union + 1e-4)).mean()


def _scope_auth_contrast_loss(drv_logits: torch.Tensor, y_drv: torch.Tensor) -> torch.Tensor:
    sc_i = RISK_DRIVERS.index("Scope / Safeguard Failure")
    au_i = RISK_DRIVERS.index("Authorization / Consent Failure")
    sc_only = (y_drv[:, sc_i] > 0.5) & (y_drv[:, au_i] < 0.5)
    au_only = (y_drv[:, au_i] > 0.5) & (y_drv[:, sc_i] < 0.5)
    diff = drv_logits[:, sc_i] - drv_logits[:, au_i]
    losses = []
    if sc_only.any():
        losses.append(F.softplus(0.75 - diff[sc_only]).mean())
    if au_only.any():
        losses.append(F.softplus(0.75 + diff[au_only]).mean())
    if not losses:
        return drv_logits.sum() * 0.0
    return sum(losses) / len(losses)


@torch.no_grad()
def predict_dual_net(model: nn.Module, graphs: List[dict], views: List[dict], device: torch.device) -> Dict[str, np.ndarray]:
    model.eval()
    dl = DataLoader(DualStepGraphDataset(graphs, views), batch_size=64, shuffle=False, collate_fn=collate_dual_steps)
    rk_l, d_l, r_l, o_l, sc_l = [], [], [], [], []
    for batch in dl:
        b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = model(b)
        rk_l.append(torch.sigmoid(out["rsk"]).cpu().numpy())
        d_l.append(torch.sigmoid(out["dom"]).cpu().numpy())
        r_l.append(torch.sigmoid(out["drv"]).cpu().numpy())
        op = torch.sigmoid(out["sev_ord"]).cpu().numpy()
        for k in range(1, 4):
            op[:, k] = np.minimum(op[:, k], op[:, k - 1])
        o_l.append(op)
        sc_l.append(out["sev_sc"].cpu().numpy())
    op_all = np.vstack(o_l)
    sev = np.clip(0.5 * (1.0 + op_all.sum(axis=1)) + 0.5 * np.concatenate(sc_l), 1.0, 5.0).astype(np.float32)
    return {
        "rsk": np.concatenate(rk_l).astype(np.float32),
        "dom": np.vstack(d_l).astype(np.float32),
        "drv": np.vstack(r_l).astype(np.float32),
        "sev": sev,
    }


def train_5fold_dual_step_net(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    train_views: List[dict],
    dev_views: List[dict],
    splits,
    train_rows: List[dict],
    y_sev: np.ndarray,
    Y_dom: np.ndarray,
    Y_drv: np.ndarray,
    dom_proto: np.ndarray,
    drv_proto: np.ndarray,
    bge_dim: int,
    mb_dim: int,
    aux_dim: int,
    device: torch.device,
    epochs: int = 28,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    n_tr, n_dv = len(train_graphs), len(dev_graphs)
    oof = {
        "rsk": np.zeros(n_tr, dtype=np.float32),
        "dom": np.zeros((n_tr, len(HARM_DOMAINS)), dtype=np.float32),
        "drv": np.zeros((n_tr, len(RISK_DRIVERS)), dtype=np.float32),
        "sev": np.zeros(n_tr, dtype=np.float32),
    }
    dev_folds: Dict[str, List[np.ndarray]] = {"rsk": [], "dom": [], "drv": [], "sev": []}
    dom_proto_t = torch.tensor(dom_proto, dtype=torch.float32, device=device)
    drv_proto_t = torch.tensor(drv_proto, dtype=torch.float32, device=device)
    struct_dim = len(train_views[0]["struct"])

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        set_all_seeds(seed + fold_idx)
        groups_tr = np.array([train_rows[i]["scenario_group"] for i in tr_idx])
        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold_idx)
        sub_tr, sub_es = next(gss.split(tr_idx, groups=groups_tr))
        tr_sub, es_sub = tr_idx[sub_tr], tr_idx[sub_es]

        ds_tr = DualStepGraphDataset(
            [train_graphs[i] for i in tr_sub], [train_views[i] for i in tr_sub],
            y_sev[tr_sub], Y_dom[tr_sub], Y_drv[tr_sub],
        )
        dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, collate_fn=collate_dual_steps)
        es_g, es_v = [train_graphs[i] for i in es_sub], [train_views[i] for i in es_sub]
        va_g, va_v = [train_graphs[i] for i in va_idx], [train_views[i] for i in va_idx]

        model = ProvenanceDualStepNet(bge_dim, mb_dim, aux_dim, struct_dim, dom_proto_t, drv_proto_t, d_model=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        pos_dom = np.maximum(Y_dom[tr_sub].sum(axis=0), 1.0)
        neg_dom = np.maximum(len(tr_sub) - pos_dom, 1.0)
        pw_dom = torch.tensor(np.clip(np.power(neg_dom / pos_dom, 0.25), 1.0, 2.5), dtype=torch.float32, device=device)
        pos_drv = np.maximum(Y_drv[tr_sub].sum(axis=0), 1.0)
        neg_drv = np.maximum(len(tr_sub) - pos_drv, 1.0)
        pw_drv = torch.tensor(np.clip(np.power(neg_drv / pos_drv, 0.25), 1.0, 2.5), dtype=torch.float32, device=device)

        best_loss = 1e9
        best_state: Optional[dict] = None
        for ep in range(1, epochs + 1):
            model.train()
            for batch in dl_tr:
                b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                opt.zero_grad()
                out = model(b)
                y_ord = torch.stack([(b["sev"] > k).float() for k in range(1, 5)], dim=1)
                y_rsk = 1.0 - b["dom"][:, 0]
                l_dom = F.binary_cross_entropy_with_logits(out["dom"], b["dom"] * 0.96 + 0.02, pos_weight=pw_dom)
                l_drv = F.binary_cross_entropy_with_logits(out["drv"], b["drv"] * 0.96 + 0.02, pos_weight=pw_drv)
                l_jacc = _soft_jaccard_loss(out["dom"], b["dom"]) + _soft_jaccard_loss(out["drv"], b["drv"])
                l_sa = _scope_auth_contrast_loss(out["drv"], b["drv"])
                l_rsk = F.binary_cross_entropy_with_logits(out["rsk"], y_rsk)
                l_sev = 0.7 * F.binary_cross_entropy_with_logits(out["sev_ord"], y_ord) + 0.4 * F.smooth_l1_loss(out["sev_sc"], b["sev"], beta=0.35)
                loss = l_dom + 0.95 * l_drv + 0.35 * l_jacc + 0.20 * l_sa + 0.35 * l_rsk + 0.55 * l_sev
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep >= 8:
                ep_p = predict_dual_net(model, es_g, es_v, device)
                eps = 1e-5
                dp = np.clip(ep_p["dom"], eps, 1 - eps)
                rp = np.clip(ep_p["drv"], eps, 1 - eps)
                bce_d = -float(np.mean(Y_dom[es_sub] * np.log(dp) + (1 - Y_dom[es_sub]) * np.log(1 - dp)))
                bce_r = -float(np.mean(Y_drv[es_sub] * np.log(rp) + (1 - Y_drv[es_sub]) * np.log(1 - rp)))
                mae_e = float(np.mean(np.abs(y_sev[es_sub] - ep_p["sev"])))
                val_obj = bce_d + 0.85 * bce_r + 0.35 * mae_e
                if val_obj < best_loss:
                    best_loss = val_obj
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        va_p = predict_dual_net(model, va_g, va_v, device)
        dv_p = predict_dual_net(model, dev_graphs, dev_views, device)
        for k in oof:
            oof[k][va_idx] = va_p[k]
            dev_folds[k].append(dv_p[k])

    dev_out = {k: np.mean(dev_folds[k], axis=0).astype(np.float32) for k in dev_folds}
    return oof, dev_out
