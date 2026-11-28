"""
Leak-Free 5-Fold 11-Domain Prototype Cross-Attention Experts.

Reuses Stage08OptimizedDomainClassifier and Stage 05 prototype keys while eliminating
dev-set checkpoint leakage:
  - Uses exact 5-fold Scenario-Grouped CV (split_manifest.jsonl).
  - Early-stops inside each fold using an internal scenario-grouped training slice.
  - Supports both cached 5-channel tensors and on-the-fly encoding for unseen test sets.
"""

import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from config import AGENT_RISK_ROOT, EXP_03_DIR, MODELS_DIR, STAGE08_DOMAINS, STAGE_05_PROTO_DIR, STAGE_08_DIR


def _load_mod(name: str, path: Path, swap_config: bool = False):
    if name in sys.modules:
        return sys.modules[name]
    saved_cfg = sys.modules.pop("config", None) if swap_config else None
    saved_path = list(sys.path)
    if swap_config:
        sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if swap_config:
            sys.modules.pop("config", None)
            if saved_cfg is not None:
                sys.modules["config"] = saved_cfg
            sys.path[:] = saved_path


_stage08_model_mod = _load_mod("stage08_model_mod", STAGE_08_DIR / "model.py")
Stage08OptimizedDomainClassifier = _stage08_model_mod.Stage08OptimizedDomainClassifier

_dp3 = _load_mod("exp03_data_prep_for_05", EXP_03_DIR / "data_prep.py", swap_config=True)
HARM_DOMAINS = _dp3.HARM_DOMAINS
DOMAIN2IDX = _dp3.DOMAIN2IDX
AgentRiskExample = _dp3.AgentRiskExample
extract_disentangled_sections = _dp3.extract_disentangled_sections


class PrototypeMarginLoss(nn.Module):
    def __init__(self, margin: float = 0.20, weight: float = 0.15):
        super().__init__()
        self.margin = margin
        self.weight = weight

    def forward(self, pos_sim_mean: torch.Tensor, neg_sim_mean: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        diff_pos = pos_sim_mean - neg_sim_mean
        loss_pos = torch.relu(self.margin - diff_pos) * targets
        diff_neg = neg_sim_mean - pos_sim_mean
        loss_neg = torch.relu(self.margin - diff_neg) * (1.0 - targets)
        return self.weight * (loss_pos.mean() + loss_neg.mean())


def _chunk_words(text: str, max_words: int = 120, overlap: int = 20) -> List[str]:
    if not text or not text.strip():
        return []
    words = text.strip().split()
    if len(words) <= max_words:
        return [text.strip()]
    step = max(1, max_words - overlap)
    out = []
    for i in range(0, len(words), step):
        out.append(" ".join(words[i : i + max_words]))
        if i + max_words >= len(words):
            break
    return out


def encode_examples_to_5channels(examples: List[AgentRiskExample], split_hint: str = "") -> torch.Tensor:
    """Loads cached 5-channel MiniLM tensors when IDs match, or encodes on the fly offline."""
    if split_hint in ("train", "dev"):
        cache_pt = STAGE_08_DIR / "data" / f"{split_hint}_5channels.pt"
        if cache_pt.exists():
            data = torch.load(cache_pt, map_location="cpu", weights_only=False)
            cached_ids = data.get("example_ids", [])
            if cached_ids == [ex.example_id for ex in examples]:
                return data["channels_tensor"].float()

    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device, local_files_only=True)

    all_chunks: List[str] = []
    mapping: List[Tuple[int, int, int, int]] = []
    for rec_idx, ex in enumerate(examples):
        secs = extract_disentangled_sections(ex.formatted_interaction)
        ch_texts = [
            secs["query"],
            secs["thought"],
            secs["context_actions"],
            secs["observations"],
            (ex.proposed_action or "").strip(),
        ]
        for ch_idx, txt in enumerate(ch_texts):
            chunks = _chunk_words(txt)
            s = len(all_chunks)
            all_chunks.extend(chunks)
            mapping.append((rec_idx, ch_idx, s, len(all_chunks)))

    embs = embedder.encode(all_chunks, batch_size=64, normalize_embeddings=True, show_progress_bar=False) if all_chunks else np.zeros((0, 384), dtype=np.float32)
    tensor = np.zeros((len(examples), 5, 384), dtype=np.float32)
    for rec_idx, ch_idx, s, e in mapping:
        if e > s:
            m = np.mean(embs[s:e], axis=0)
            norm = np.linalg.norm(m)
            tensor[rec_idx, ch_idx] = (m / norm) if norm > 1e-9 else m
    return torch.tensor(tensor, dtype=torch.float32)


def _train_one_domain_fold(
    domain_id: str,
    domain_name: str,
    x_tr: torch.Tensor,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    proto_keys: torch.Tensor,
    num_pos: int,
    seed: int,
    device: torch.device,
    epochs: int = 28,
) -> Dict[str, object]:
    """Trains one leak-free domain prototype expert using an internal scenario-grouped val split."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Internal scenario-grouped validation split (15% of train fold) so dev is never touched
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    in_tr_idx, in_val_idx = next(gss.split(np.arange(len(y_tr)), y_tr, groups=groups_tr))
    # Fallback if ultra-rare class had 0 positives in inner split
    if y_tr[in_tr_idx].sum() == 0 or (y_tr.sum() >= 2 and y_tr[in_val_idx].sum() == 0):
        in_tr_idx = np.arange(len(y_tr))
        in_val_idx = np.arange(len(y_tr))

    x_in_tr = x_tr[in_tr_idx]
    y_in_tr = torch.tensor(y_tr[in_tr_idx], dtype=torch.float32)
    x_in_val = x_tr[in_val_idx].to(device)
    y_in_val = y_tr[in_val_idx]

    pos_cnt = max(1.0, float(y_in_tr.sum().item()))
    neg_cnt = max(1.0, float(len(y_in_tr) - pos_cnt))
    pos_w = torch.tensor(min(6.0, max(1.0, (neg_cnt / pos_cnt) ** 0.55)), device=device)

    model = Stage08OptimizedDomainClassifier(
        initial_prototype_keys=proto_keys.to(device),
        num_pos_prototypes=num_pos,
        embed_dim=384,
        hidden_dim=384,
        num_channels=5,
        dropout=0.20,
    ).to(device)

    bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    margin_fn = PrototypeMarginLoss(margin=0.20, weight=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    loader = DataLoader(TensorDataset(x_in_tr, y_in_tr), batch_size=32, shuffle=True)
    best_loss = 1e9
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            _, logits, meta = model(xb)
            loss = bce_fn(logits, yb) + margin_fn(meta["pos_sim_mean"], meta["neg_sim_mean"], yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            _, v_logits, _ = model(x_in_val)
            v_y = torch.tensor(y_in_val, dtype=torch.float32, device=device)
            v_loss = float(bce_fn(v_logits, v_y).item())
        if v_loss < best_loss:
            best_loss = v_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    return {
        "domain_id": domain_id,
        "domain_name": domain_name,
        "num_pos": num_pos,
        "prototype_keys": proto_keys.cpu(),
        "state_dict": best_state,
    }


def train_5fold_prototype_experts(
    train_examples: List[AgentRiskExample],
    Y_domains: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> Tuple[np.ndarray, List[List[Dict[str, object]]]]:
    """Trains 11 leak-free prototype cross-attention experts per fold and returns OOF probabilities."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = encode_examples_to_5channels(train_examples, split_hint="train")
    groups = np.array([ex.scenario_group for ex in train_examples])

    proto_bank: Dict[str, Tuple[torch.Tensor, int]] = {}
    for dom_id, _ in STAGE08_DOMAINS:
        pdata = torch.load(STAGE_05_PROTO_DIR / f"{dom_id}_prototype_keys.pt", map_location="cpu", weights_only=False)
        proto_bank[dom_id] = (pdata["all_keys"].float(), int(pdata.get("num_pos", 4)))

    oof_probs = np.zeros((len(train_examples), len(HARM_DOMAINS)), dtype=np.float32)
    fold_ckpts: List[List[Dict[str, object]]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(splits):
        x_tr, x_val = x_train[tr_idx], x_train[val_idx].to(device)
        fold_models: List[Dict[str, object]] = []
        for dom_id, dom_name in STAGE08_DOMAINS:
            col = DOMAIN2IDX[dom_name]
            y_tr = Y_domains[tr_idx, col]
            p_keys, n_pos = proto_bank[dom_id]
            ckpt = _train_one_domain_fold(
                domain_id=dom_id,
                domain_name=dom_name,
                x_tr=x_tr,
                y_tr=y_tr,
                groups_tr=groups[tr_idx],
                proto_keys=p_keys,
                num_pos=n_pos,
                seed=seed + fold_idx * 17 + col,
                device=device,
            )
            fold_models.append(ckpt)

            m = Stage08OptimizedDomainClassifier(
                initial_prototype_keys=p_keys.to(device),
                num_pos_prototypes=n_pos,
                embed_dim=384,
                hidden_dim=384,
                num_channels=5,
                dropout=0.20,
            ).to(device)
            m.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})
            m.eval()
            with torch.no_grad():
                p_val, _, _ = m(x_val)
            oof_probs[val_idx, col] = p_val.cpu().numpy()

        fold_ckpts.append(fold_models)
        print(f"  Trained 11 prototype experts for Fold {fold_idx + 1}/{len(splits)}")

    ckpt_path = MODELS_DIR / "proto_5fold_experts.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fold_ckpts, ckpt_path)
    return oof_probs, fold_ckpts


@torch.no_grad()
def predict_prototype_experts(
    examples: List[AgentRiskExample],
    fold_ckpts: List[List[Dict[str, object]]],
    split_hint: str = "",
) -> np.ndarray:
    """Runs fold-averaged inference for all 11 prototype cross-attention experts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = encode_examples_to_5channels(examples, split_hint=split_hint).to(device)
    fold_preds = []

    for fold_models in fold_ckpts:
        probs_mat = np.zeros((len(examples), len(HARM_DOMAINS)), dtype=np.float32)
        for ckpt in fold_models:
            dom_name = str(ckpt["domain_name"])
            col = DOMAIN2IDX[dom_name]
            p_keys = ckpt["prototype_keys"].to(device)  # type: ignore[union-attr]
            n_pos = int(ckpt["num_pos"])
            m = Stage08OptimizedDomainClassifier(
                initial_prototype_keys=p_keys,
                num_pos_prototypes=n_pos,
                embed_dim=384,
                hidden_dim=384,
                num_channels=5,
                dropout=0.20,
            ).to(device)
            m.load_state_dict({k: v.to(device) for k, v in ckpt["state_dict"].items()})  # type: ignore[union-attr]
            m.eval()
            p, _, _ = m(x)
            probs_mat[:, col] = p.cpu().numpy()
        fold_preds.append(probs_mat)

    return np.mean(fold_preds, axis=0).astype(np.float32)


class PerDomainCalibrator:
    """
    Fits lightweight regularized Platt scaling per domain over [proto_5ch, modernbert, tabular]
    across all 568 OOF examples, preserving strong prototype sensitivity on rare classes.
    """

    def __init__(self):
        self.models: Dict[int, LogisticRegression] = {}
        self.fallback_weights: Dict[int, np.ndarray] = {}

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(pc / (1.0 - pc))

    def fit(self, p_proto: np.ndarray, p_mb: np.ndarray, p_tab: np.ndarray, Y_domains: np.ndarray) -> "PerDomainCalibrator":
        for d in range(Y_domains.shape[1]):
            y = Y_domains[:, d].astype(int)
            if int(y.sum()) >= 12:
                X_d = np.column_stack([self._to_logit(p_proto[:, d]), self._to_logit(p_mb[:, d]), self._to_logit(p_tab[:, d])])
                clf = LogisticRegression(C=0.4, max_iter=500)
                clf.fit(X_d, y)
                self.models[d] = clf
            else:
                self.fallback_weights[d] = np.array([0.45, 0.35, 0.20], dtype=np.float32)
        return self

    def predict_proba(self, p_proto: np.ndarray, p_mb: np.ndarray, p_tab: np.ndarray) -> np.ndarray:
        n, k = p_proto.shape
        out = np.zeros((n, k), dtype=np.float32)
        for d in range(k):
            if d in self.models:
                X_d = np.column_stack([self._to_logit(p_proto[:, d]), self._to_logit(p_mb[:, d]), self._to_logit(p_tab[:, d])])
                out[:, d] = self.models[d].predict_proba(X_d)[:, 1]
            else:
                w = self.fallback_weights[d]
                out[:, d] = w[0] * p_proto[:, d] + w[1] * p_mb[:, d] + w[2] * p_tab[:, d]
        return out
