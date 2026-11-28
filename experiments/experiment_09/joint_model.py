"""Joint ModernBERT-base + Provenance Tree R-GAT Neural Architecture (Experiment 09)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from config import HARM_DOMAINS, NUM_EDGE_TYPES, RISK_DRIVERS, ROLE_TO_ID


class AttentionMeanPooler(nn.Module):
    """Exact Attention+Mean sequence pooler matching exp03 checkpoints."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.attn_score = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = hidden_states.float()
        mask = attention_mask.float().unsqueeze(-1)
        mean_pool = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        logits = self.attn_score(h).squeeze(-1).masked_fill(attention_mask == 0, -1e9)
        attn_w = F.softmax(logits, dim=-1).unsqueeze(-1)
        attn_pool = (h * attn_w).sum(dim=1)
        return torch.cat([mean_pool, attn_pool], dim=-1)


class RelationalGATLayer(nn.Module):
    """4-head edge-typed graph attention layer over step nodes."""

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
            keep[..., 2] = 1.0  # preserve USER_INTENT
            keep[..., 6] = 1.0  # preserve SELF_LOOP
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
        return self.norm2(h + self.ffn(h))


class JointModernBERTRGAT(nn.Module):
    """Differentiable end-to-end ModernBERT -> Span Pooling -> Provenance R-GAT + Seq Shortcut."""

    def __init__(self, model_name: str, struct_dim: int = 18, d_model: int = 256, use_grad_checkpointing: bool = True):
        super().__init__()
        try:
            cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
        except OSError:
            cfg = AutoConfig.from_pretrained(model_name)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        if hasattr(cfg, "use_cache"):
            cfg.use_cache = False

        try:
            self.backbone = AutoModel.from_pretrained(model_name, config=cfg, local_files_only=True)
        except OSError:
            self.backbone = AutoModel.from_pretrained(model_name, config=cfg)

        if use_grad_checkpointing and hasattr(self.backbone, "gradient_checkpointing_enable"):
            try:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.backbone.gradient_checkpointing_enable()

        h = int(cfg.hidden_size)
        self.d_bert = h
        self.pooler = AttentionMeanPooler(h)
        self.shared_proj = nn.Sequential(
            nn.LayerNorm(h * 2),
            nn.Dropout(0.20),
            nn.Linear(h * 2, h),
            nn.GELU(),
            nn.Dropout(0.15),
        )

        # Differentiable node encoder: contextual ModernBERT span vector + struct + 4 live cosines
        self.in_proj = nn.Sequential(
            nn.Linear(h + struct_dim + 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.role_emb = nn.Embedding(5, d_model)
        self.layer1 = RelationalGATLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.layer2 = RelationalGATLayer(d_model, n_heads=4, n_edge_types=NUM_EDGE_TYPES, dropout=0.25)
        self.obs_attn = nn.Linear(d_model * 2, 1)

        readout_dim = d_model * 5 + h + 6
        self.graph_proj = nn.Sequential(
            nn.Linear(readout_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        # Gated fusion of sequence representation (warm-started) + provenance graph representation
        self.seq_to_joint = nn.Sequential(nn.Linear(h, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fuse_gate = nn.Linear(d_model * 2, d_model)

        self.risky_head = nn.Linear(d_model, 1)
        self.dom_head = nn.Linear(d_model, len(HARM_DOMAINS))
        self.drv_head = nn.Linear(d_model, len(RISK_DRIVERS))
        self.sev_ord_head = nn.Linear(d_model, 4)
        self.sev_scalar_head = nn.Linear(d_model, 1)

    def load_exp03_fold_weights(self, ckpt_path: Path) -> None:
        """Warm-start ModernBERT backbone, pooler, and shared_proj from fold-safe exp03 checkpoint."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        own = self.state_dict()
        loaded = 0
        for prefix in ("backbone.", "pooler.", "shared_proj."):
            for k, v in sd.items():
                if k.startswith(prefix) and k in own and own[k].shape == v.shape:
                    own[k].copy_(v)
                    loaded += 1
        print(f"  Warm-started {loaded} tensors from {ckpt_path.name}")

    def set_trainable_backbone_layers(self, n_top_layers: int) -> None:
        """0 = freeze entire ModernBERT backbone; K > 0 = unfreeze top K layers (+embeddings if all)."""
        total_layers = len(self.backbone.layers)
        if n_top_layers >= total_layers or n_top_layers < 0:
            for p in self.backbone.parameters():
                p.requires_grad = True
            return
        for p in self.backbone.parameters():
            p.requires_grad = False
        if n_top_layers == 0:
            return
        start_idx = max(0, total_layers - n_top_layers)
        for idx in range(start_idx, total_layers):
            for p in self.backbone.layers[idx].parameters():
                p.requires_grad = True
        if hasattr(self.backbone, "final_norm"):
            for p in self.backbone.final_norm.parameters():
                p.requires_grad = True

    def _live_cosine_features(self, h_nodes: torch.Tensor, roles: torch.Tensor, node_mask: torch.Tensor, u_idx: torch.Tensor, p_idx: torch.Tensor) -> torch.Tensor:
        b_size, n_nodes, _ = h_nodes.shape
        b_range = torch.arange(b_size, device=h_nodes.device)
        h_norm = F.normalize(h_nodes.float(), p=2, dim=-1)

        u_vec = h_norm[b_range, u_idx].unsqueeze(1)
        p_vec = h_norm[b_range, p_idx].unsqueeze(1)

        obs_mask = ((roles == ROLE_TO_ID["OBSERVATION"]) & node_mask).float().unsqueeze(-1)
        has_obs = obs_mask.sum(dim=1, keepdim=True) > 0
        obs_sum = (h_norm * obs_mask).sum(dim=1, keepdim=True)
        obs_vec = torch.where(has_obs, F.normalize(obs_sum, p=2, dim=-1), u_vec)

        sim_u = (h_norm * u_vec).sum(dim=-1)
        sim_p = (h_norm * p_vec).sum(dim=-1)
        sim_o = (h_norm * obs_vec).sum(dim=-1)

        obs_to_p = torch.where(obs_mask.squeeze(-1) > 0, sim_p, torch.full_like(sim_p, -1.0))
        max_o_to_p = torch.where(has_obs.squeeze(-1), obs_to_p.max(dim=1, keepdim=True).values, torch.zeros((b_size, 1), device=h_nodes.device))
        return torch.stack([sim_u, sim_p, sim_o, max_o_to_p.expand(b_size, n_nodes)], dim=-1)

    def forward(self, batch: dict) -> Dict[str, torch.Tensor]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        backbone_trainable = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(self.training and backbone_trainable):
            out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            h_tok = out.last_hidden_state.float()

        # Differentiable span pooling: (B, N_max, T) @ (B, T, H) -> (B, N_max, H)
        h_nodes = torch.bmm(batch["span_mask"], h_tok)
        cos_feats = self._live_cosine_features(h_nodes, batch["roles"], batch["node_mask"], batch["user_idx"], batch["prop_idx"])
        x_in = torch.cat([h_nodes, batch["struct_feats"], cos_feats], dim=-1)

        h = self.in_proj(x_in) + 0.25 * self.role_emb(batch["roles"])
        h = self.layer1(h, batch["adj"], batch["node_mask"])
        h = self.layer2(h, batch["adj"], batch["node_mask"])

        b_range = torch.arange(h.size(0), device=h.device)
        p_idx, u_idx = batch["prop_idx"], batch["user_idx"]
        h_prop = h[b_range, p_idx]
        h_user = h[b_range, u_idx]
        raw_prop = h_nodes[b_range, p_idx]

        obs_mask = (batch["roles"] == ROLE_TO_ID["OBSERVATION"]) & batch["node_mask"]
        has_obs = obs_mask.any(dim=1)
        prop_exp = h_prop.unsqueeze(1).expand_as(h)
        obs_scores = self.obs_attn(torch.cat([prop_exp, h], dim=-1)).squeeze(-1).masked_fill(~obs_mask, -1e9)
        obs_w = torch.where(has_obs.unsqueeze(1), F.softmax(obs_scores, dim=-1), torch.zeros_like(obs_scores))
        h_obs_pool = torch.bmm(obs_w.unsqueeze(1), h).squeeze(1)

        rep = torch.cat([h_prop, h_user, h_prop - h_user, h_prop * h_user, h_obs_pool, raw_prop, batch["gmeta"]], dim=-1)
        z_graph = self.graph_proj(rep)

        z_seq = self.seq_to_joint(self.shared_proj(self.pooler(h_tok, attention_mask)))
        alpha = torch.sigmoid(self.fuse_gate(torch.cat([z_graph, z_seq], dim=-1)))
        z = alpha * z_graph + (1.0 - alpha) * z_seq

        return {
            "risky_logits": self.risky_head(z).squeeze(-1),
            "dom_logits": self.dom_head(z),
            "drv_logits": self.drv_head(z),
            "sev_ord_logits": self.sev_ord_head(z),
            "sev_scalar": self.sev_scalar_head(z).squeeze(-1),
        }
