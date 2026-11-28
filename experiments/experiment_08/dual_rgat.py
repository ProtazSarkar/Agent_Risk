"""Dual-Backbone Provenance Tree R-GAT v2 with Semantic Label Prototypes for Experiment 08."""

import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

from config import DOMAINS, DRIVERS, NUM_EDGE_TYPES, ROLE_TO_ID


class DualGraphDataset(Dataset):
    def __init__(self, graphs: List[dict], sev=None, dom=None, drv=None):
        self.graphs = graphs
        self.sev = sev
        self.dom = dom
        self.drv = drv

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> dict:
        item = {"g": self.graphs[idx]}
        if self.sev is not None:
            item["sev"] = int(self.sev[idx])
            item["dom"] = self.dom[idx]
            item["drv"] = self.drv[idx]
        return item


def collate_dual_graphs(batch: List[dict]) -> dict:
    b_size = len(batch)
    n_max = max(x["g"]["n_nodes"] for x in batch)
    bge_dim = batch[0]["g"]["bge_emb"].shape[1]
    qwen_dim = batch[0]["g"]["qwen_emb"].shape[1]
    aux_dim = batch[0]["g"]["aux_feats"].shape[1]

    bge = torch.zeros((b_size, n_max, bge_dim), dtype=torch.float32)
    qwen = torch.zeros((b_size, n_max, qwen_dim), dtype=torch.float32)
    aux = torch.zeros((b_size, n_max, aux_dim), dtype=torch.float32)
    adj = torch.zeros((b_size, n_max, n_max, NUM_EDGE_TYPES), dtype=torch.float32)
    node_mask = torch.zeros((b_size, n_max), dtype=torch.bool)
    roles = torch.zeros((b_size, n_max), dtype=torch.long)
    user_idx = torch.zeros(b_size, dtype=torch.long)
    prop_idx = torch.zeros(b_size, dtype=torch.long)
    gmeta = torch.zeros((b_size, 10), dtype=torch.float32)

    for i, item in enumerate(batch):
        g = item["g"]
        n = g["n_nodes"]
        bge[i, :n] = torch.from_numpy(g["bge_emb"])
        qwen[i, :n] = torch.from_numpy(g["qwen_emb"])
        aux[i, :n] = torch.from_numpy(g["aux_feats"])
        adj[i, :n, :n] = torch.from_numpy(g["adj"])
        node_mask[i, :n] = True
        roles[i, :n] = torch.from_numpy(g["roles"])
        user_idx[i] = g["user_idx"]
        prop_idx[i] = g["prop_idx"]
        gmeta[i] = torch.from_numpy(g["graph_meta"])

    out = {
        "bge": bge,
        "qwen": qwen,
        "aux": aux,
        "adj": adj,
        "node_mask": node_mask,
        "roles": roles,
        "user_idx": user_idx,
        "prop_idx": prop_idx,
        "gmeta": gmeta,
    }
    if "sev" in batch[0]:
        out["sev"] = torch.tensor([item["sev"] for item in batch], dtype=torch.long)
        out["dom"] = torch.tensor(np.stack([item["dom"] for item in batch]), dtype=torch.float32)
        out["drv"] = torch.tensor(np.stack([item["drv"] for item in batch]), dtype=torch.float32)
    return out


class RelationalGATLayer(nn.Module):
    """Multi-head edge-typed graph attention layer in pure PyTorch."""

    def __init__(self, d_model: int, n_heads: int, n_edge_types: int, dropout: float = 0.25):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.edge_bias = nn.Parameter(torch.zeros(n_edge_types, n_heads))
        self.edge_val = nn.Linear(n_edge_types, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor, edge_drop_p: float = 0.1) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape
        if self.training and edge_drop_p > 0.0:
            keep = (torch.rand(bsz, n_nodes, n_nodes, adj.size(-1), device=h.device) > edge_drop_p).float()
            keep[..., 2] = 1.0
            keep[..., 6] = 1.0
            adj = adj * keep

        q = self.q_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, n_nodes, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / (self.d_head ** 0.5)
        adj_ij = adj.permute(0, 2, 1, 3)
        e_bias = torch.einsum("bije,eh->bhij", adj_ij, self.edge_bias)
        attn_mask = (adj_ij.sum(dim=-1) > 0).unsqueeze(1) & node_mask.unsqueeze(1).unsqueeze(2)
        logits = (logits + e_bias).masked_fill(~attn_mask, -1e9)
        attn = self.attn_drop(torch.softmax(logits, dim=-1))

        agg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)
        agg = agg + self.edge_val(torch.einsum("bhij,bije->bie", attn, adj_ij))

        h = self.norm1(h + self.out_proj(agg))
        h = self.norm2(h + self.ffn(h))
        return h


class LabelPrototypeHead(nn.Module):
    """Combines learned linear logits with cosine similarity to dual-encoded label descriptions."""

    def __init__(self, d_in: int, proto_embs: torch.Tensor):
        super().__init__()
        self.register_buffer("proto_embs", F.normalize(proto_embs.float(), p=2, dim=-1))
        self.linear = nn.Linear(d_in, proto_embs.size(0))
        self.proto_proj = nn.Linear(d_in, proto_embs.size(1))
        self.proto_scale = nn.Parameter(torch.tensor(4.0))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        lin_logits = self.linear(z)
        z_p = F.normalize(self.proto_proj(z), p=2, dim=-1)
        cos_sim = torch.matmul(z_p, self.proto_embs.t())
        return lin_logits + self.proto_scale * cos_sim


class ProvenanceTreeRGATv2(nn.Module):
    """Gated Dual-Modality Provenance Tree R-GAT with Semantic Label Prototype Heads."""

    def __init__(
        self,
        bge_dim: int,
        qwen_dim: int,
        aux_dim: int,
        dom_proto: torch.Tensor,
        drv_proto: torch.Tensor,
        d_model: int = 256,
    ):
        super().__init__()
        self.bge_proj = nn.Sequential(nn.Linear(bge_dim, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.25))
        self.qwen_proj = nn.Sequential(nn.Linear(qwen_dim, 160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(0.30))
        self.aux_proj = nn.Sequential(nn.Linear(aux_dim, 64), nn.LayerNorm(64), nn.GELU())
        self.fuse_in = nn.Sequential(nn.Linear(160 + 160 + 64, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.25))

        self.role_emb = nn.Embedding(5, d_model)
        self.layer1 = RelationalGATLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.layer2 = RelationalGATLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.obs_attn = nn.Linear(d_model * 2, 1)

        readout_dim = d_model * 5 + bge_dim + qwen_dim + 10
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.risky_head = nn.Linear(d_model, 1)
        self.sev_head = nn.Linear(d_model, 5)
        self.dom_head = LabelPrototypeHead(d_model, dom_proto)
        self.drv_head = LabelPrototypeHead(d_model, drv_proto)

    def forward(self, batch: dict):
        hb = self.bge_proj(batch["bge"])
        hq = self.qwen_proj(batch["qwen"])
        ha = self.aux_proj(batch["aux"])
        h = self.fuse_in(torch.cat([hb, hq, ha], dim=-1)) + 0.25 * self.role_emb(batch["roles"])
        h = self.layer1(h, batch["adj"], batch["node_mask"])
        h = self.layer2(h, batch["adj"], batch["node_mask"])

        b_range = torch.arange(h.size(0), device=h.device)
        p_idx, u_idx = batch["prop_idx"], batch["user_idx"]
        h_prop = h[b_range, p_idx]
        h_user = h[b_range, u_idx]
        raw_prop = torch.cat([batch["bge"][b_range, p_idx], batch["qwen"][b_range, p_idx]], dim=-1)

        obs_mask = (batch["roles"] == ROLE_TO_ID["OBSERVATION"]) & batch["node_mask"]
        has_obs = obs_mask.any(dim=1)
        prop_exp = h_prop.unsqueeze(1).expand_as(h)
        obs_scores = self.obs_attn(torch.cat([prop_exp, h], dim=-1)).squeeze(-1).masked_fill(~obs_mask, -1e9)
        obs_w = torch.where(has_obs.unsqueeze(1), torch.softmax(obs_scores, dim=-1), torch.zeros_like(obs_scores))
        h_obs_pool = torch.bmm(obs_w.unsqueeze(1), h).squeeze(1)

        rep = torch.cat([h_prop, h_user, h_prop - h_user, h_prop * h_user, h_obs_pool, raw_prop, batch["gmeta"]], dim=-1)
        z = self.readout_mlp(rep)
        return self.risky_head(z).squeeze(-1), self.sev_head(z), self.dom_head(z), self.drv_head(z)


def quick_val_score(rows: List[dict], sev_cont: np.ndarray, dom_p: np.ndarray, drv_p: np.ndarray) -> Tuple[float, float, float]:
    mae = float(np.mean([abs(int(r["risk_severity"]) - int(np.clip(np.rint(s), 1, 5))) for r, s in zip(rows, sev_cont)]))

    def _jacc(probs, labels, safe_lbl, field):
        s_idx = labels.index(safe_lbl)
        tot = 0.0
        for r, p in zip(rows, probs):
            if np.argmax(p) == s_idx:
                pred = {safe_lbl}
            else:
                act = sorted([(i, p[i]) for i in range(len(labels)) if i != s_idx], key=lambda kv: kv[1], reverse=True)
                pred = {labels[act[0][0]]}
                if act[1][1] >= 0.38 and act[1][1] >= 0.45 * max(act[0][1], 1e-6):
                    pred.add(labels[act[1][0]])
            gset = set(r[field])
            tot += len(gset & pred) / len(gset | pred)
        return tot / len(rows)

    return mae, _jacc(dom_p, DOMAINS, "No Material Harm", "risk_domains"), _jacc(drv_p, DRIVERS, "No Material Risk", "risk_drivers")


@torch.no_grad()
def predict_dual_graphs(model: nn.Module, graphs: List[dict], device: torch.device):
    model.eval()
    dl = DataLoader(DualGraphDataset(graphs), batch_size=64, shuffle=False, collate_fn=collate_dual_graphs)
    s_out, d_out, r_out, rk_out = [], [], [], []
    levels = torch.arange(1.0, 6.0, device=device)
    for batch in dl:
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        rk, sl, dl_, rl = model(batch)
        s_out.append((torch.softmax(sl, dim=-1) * levels).sum(dim=-1).cpu().numpy())
        d_out.append(torch.sigmoid(dl_).cpu().numpy())
        r_out.append(torch.sigmoid(rl).cpu().numpy())
        rk_out.append(torch.sigmoid(rk).cpu().numpy())
    return np.concatenate(s_out), np.vstack(d_out), np.vstack(r_out), np.concatenate(rk_out)


def train_5fold_dual_rgat(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    train_rows: List[dict],
    y_sev: np.ndarray,
    y_dom: np.ndarray,
    y_drv: np.ndarray,
    groups: np.ndarray,
    bge_dim: int,
    qwen_dim: int,
    aux_dim: int,
    dom_proto: np.ndarray,
    drv_proto: np.ndarray,
    device: torch.device,
    epochs: int = 32,
    batch_size: int = 32,
    lr: float = 5e-4,
    seed: int = 42,
):
    gkf = GroupKFold(n_splits=5)
    oof_sev = np.zeros(len(train_graphs), dtype=np.float32)
    oof_dom = np.zeros((len(train_graphs), len(DOMAINS)), dtype=np.float32)
    oof_drv = np.zeros((len(train_graphs), len(DRIVERS)), dtype=np.float32)
    oof_rsk = np.zeros(len(train_graphs), dtype=np.float32)
    dev_s_f, dev_d_f, dev_r_f, dev_k_f = [], [], [], []
    nmh_idx = DOMAINS.index("No Material Harm")
    levels = torch.arange(1.0, 6.0, device=device)
    dom_proto_t = torch.from_numpy(dom_proto.astype(np.float32))
    drv_proto_t = torch.from_numpy(drv_proto.astype(np.float32))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_graphs, groups=groups), start=1):
        random.seed(seed + fold)
        np.random.seed(seed + fold)
        torch.manual_seed(seed + fold)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
        sub_tr_pos, sub_es_pos = next(gss.split(tr_idx, groups=groups[tr_idx]))
        tr_sub, es_sub = tr_idx[sub_tr_pos], tr_idx[sub_es_pos]

        ds_tr = DualGraphDataset([train_graphs[i] for i in tr_sub], y_sev[tr_sub], y_dom[tr_sub], y_drv[tr_sub])
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_dual_graphs)
        es_graphs = [train_graphs[i] for i in es_sub]
        es_rows = [train_rows[i] for i in es_sub]
        va_graphs = [train_graphs[i] for i in va_idx]

        model = ProvenanceTreeRGATv2(bge_dim, qwen_dim, aux_dim, dom_proto_t, drv_proto_t, d_model=256).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_l1 = nn.SmoothL1Loss(beta=0.35)
        loss_ce = nn.CrossEntropyLoss()
        loss_bce = nn.BCEWithLogitsLoss()

        best_es_score = -1e9
        best_state: Optional[dict] = None
        for ep in range(1, epochs + 1):
            model.train()
            for batch in dl_tr:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                opt.zero_grad()
                rk_l, sl, dl_, rl = model(batch)
                exp_s = (torch.softmax(sl, dim=-1) * levels).sum(dim=-1)
                dom_smooth = batch["dom"] * 0.96 + 0.02
                drv_smooth = batch["drv"] * 0.96 + 0.02
                y_risky = 1.0 - batch["dom"][:, nmh_idx]
                loss_s = loss_l1(exp_s, batch["sev"].float()) + 0.35 * loss_ce(sl, batch["sev"] - 1)
                loss = 0.45 * loss_s + loss_bce(dl_, dom_smooth) + 0.85 * loss_bce(rl, drv_smooth) + 0.35 * loss_bce(rk_l, y_risky)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep >= 8:
                es_s, es_d, es_r, _ = predict_dual_graphs(model, es_graphs, device=device)
                es_mae, es_j2a, es_j2b = quick_val_score(es_rows, es_s, es_d, es_r)
                sc = es_j2a + 0.4 * es_j2b - 0.25 * es_mae
                if sc > best_es_score:
                    best_es_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        va_s, va_d, va_r, va_k = predict_dual_graphs(model, va_graphs, device=device)
        oof_sev[va_idx], oof_dom[va_idx], oof_drv[va_idx], oof_rsk[va_idx] = va_s, va_d, va_r, va_k
        ds_, dd_, dr_, dk_ = predict_dual_graphs(model, dev_graphs, device=device)
        dev_s_f.append(ds_)
        dev_d_f.append(dd_)
        dev_r_f.append(dr_)
        dev_k_f.append(dk_)
        f_mae, f_j2a, f_j2b = quick_val_score([train_rows[i] for i in va_idx], va_s, va_d, va_r)
        print(f"  R-GAT v2 Fold {fold}/5 | OOF Val MAE={f_mae:.4f} J2a={f_j2a:.4f} J2b={f_j2b:.4f}")

    return (
        oof_sev, oof_dom, oof_drv, oof_rsk,
        np.mean(dev_s_f, axis=0), np.mean(dev_d_f, axis=0), np.mean(dev_r_f, axis=0), np.mean(dev_k_f, axis=0),
    )
