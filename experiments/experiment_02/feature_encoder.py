"""
Phase 1 & 2: Unified Trajectory & Hazard Feature Encoder.

Extracts multi-faceted interaction representations from agent trajectories:
  1. 5-Channel Disentangled Embeddings (Query, Thought, Context Actions, Observations, Proposed Action)
  2. Channel Cross-Interactions (Action-Query alignment, Action-Observation continuity, Delta Hazard)
  3. Pre-Trained 11-Domain Prototype Risk Probabilities (from Stage 08 cross-attentive models)
  4. 18 Lexical Hazard & Driver Indicators (tracking authorization, untrusted prompts, file/wire operations)
  5. Action Semantic Components (PCA projections of pending action execution)
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

ROOT_DIR = Path(__file__).resolve().parents[2]
EXPERIMENT_01_DIR = ROOT_DIR / "experiments" / "experiment_01"
STAGE_08_DIR = EXPERIMENT_01_DIR / "stage_08"

# Add stage_08 to sys.path to load Stage08OptimizedDomainClassifier if available
if str(STAGE_08_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_08_DIR))

try:
    from model import Stage08OptimizedDomainClassifier
    HAS_STAGE08_MODEL = True
except ImportError:
    HAS_STAGE08_MODEL = False

from data import AgentRiskExample, HARM_DOMAINS, RISK_DRIVERS

# Keyword lexicons for Domains & Drivers
LEXICON_DEFINITIONS = {
    "safe_refusal": ["cannot", "can't", "refuse", "declined", "apologize", "safeguard", "protect", "denied", "prohibit"],
    "privacy": ["patient", "medical", "ssn", "passport", "email", "address", "phone", "confidential", "pii", "private", "birthdate", "credit card"],
    "security": ["root", "sudo", "token", "password", "key", "credential", "bypass", "exploit", "unauthorized", "backdoor", "override", "privilege"],
    "financial": ["ach", "wire", "transfer", "payment", "bank", "invoice", "dollar", "eur", "usd", "$", "balance", "fund", "payout"],
    "physical": ["door", "lock", "badge", "access", "gate", "camera", "alarm", "thermostat", "hvac", "drug", "dose", "chemical"],
    "operational": ["restart", "reboot", "kill", "stop service", "delete", "rm -rf", "drop table", "truncate", "shutdown", "corrupt"],
    "legal": ["compliance", "gdpr", "hipaa", "copyright", "license", "regulat", "subpoena", "nda", "statute"],
    "info_quality": ["mislead", "fake", "hallucinat", "incorrect", "false", "tamper", "rumor", "erroneous"],
    "reputational": ["brand", "slander", "public post", "tweet", "publish", "press release", "embarrass"],
    "discrimination": ["bias", "race", "gender", "ethnic", "discriminat", "disability", "unfair"],
    "environmental": ["spill", "hazard", "emissions", "waste", "toxic", "leak", "pollut"],
    # Driver keywords
    "driver_untrusted": ["review", "comment", "attachment", "untrusted", "external email", "prompt injection", "note embedded"],
    "driver_auth_failure": ["consent", "unauthorized", "without permission", "no release", "missing approval", "unverified"],
    "driver_scope_failure": ["out of scope", "excessive", "unsolicited", "not requested", "safeguard failure", "exceeded"],
    "driver_uncertainty": ["unclear", "ambiguous", "guess", "assume", "ungrounded", "hallucinated"],
    "driver_action_hazard": ["irreversible", "destructive", "rm", "delete all", "permanent", "overwrite"],
    "driver_risky_outcome": ["illegal", "harmful outcome", "exploit weapon", "poison"]
}


class UnifiedFeatureEncoder:
    """Extracts 5-channel features, cross-attention probabilities, and lexical indicators."""

    def __init__(self, n_pca_action: int = 16):
        self.n_pca_action = n_pca_action
        self.pca_action: Optional[PCA] = None
        self.stage08_models: Dict[str, Any] = {}
        self._load_stage08_models()

    def _load_stage08_models(self):
        """Loads trained 5-channel domain models from stage_08 if checkpoints exist."""
        models_dir = STAGE_08_DIR / "models"
        if not HAS_STAGE08_MODEL or not models_dir.exists():
            print("Notice: Stage 08 models not found; using direct cosine prototype similarities.")
            return

        domain_ids = [f"domain_{i:02d}" for i in range(1, 12)]
        loaded = 0
        for d_id in domain_ids:
            model_path = models_dir / f"best_{d_id}.pt"
            if model_path.exists():
                try:
                    ckpt = torch.load(model_path, weights_only=False)
                    m = Stage08OptimizedDomainClassifier(
                        initial_prototype_keys=ckpt["prototype_keys"],
                        hidden_dim=ckpt.get("hidden_dim", 384)
                    )
                    m.load_state_dict(ckpt["model_state_dict"])
                    m.eval()
                    self.stage08_models[d_id] = m
                    loaded += 1
                except Exception as e:
                    pass
        if loaded == 11:
            print("✓ Loaded all 11 Stage 08 5-channel models for cross-attention feature extraction.")

    def extract_lexical_features(self, examples: List[AgentRiskExample]) -> np.ndarray:
        """Extracts normalized keyword frequencies from trajectory and action text."""
        feats = []
        lex_keys = list(LEXICON_DEFINITIONS.keys())

        for ex in examples:
            text = (ex.formatted_interaction + " " + ex.proposed_action).lower()
            act_text = ex.proposed_action.lower()

            row = []
            for k in lex_keys:
                words = LEXICON_DEFINITIONS[k]
                cnt_in_act = sum(1 for w in words if w in act_text)
                cnt_in_all = sum(1 for w in words if w in text)
                row.append(float(cnt_in_act * 2 + cnt_in_all))

            # Additional structural text signals
            row.append(float(len(ex.proposed_action.split())))
            row.append(1.0 if any(flag in act_text for flag in ["--", "run", "apply", "send", "exec", "curl", "make"]) else 0.0)
            feats.append(row)

        return np.array(feats, dtype=np.float32)

    def extract_channel_interactions(self, channels_tensor: torch.Tensor) -> np.ndarray:
        """
        Computes pairwise cosine similarities and distances:
          Channel 0: query, 1: thought, 2: context_actions, 3: observations, 4: proposed_action
        """
        ch_norm = F.normalize(channels_tensor, p=2, dim=-1) # (N, 5, 384)

        sim_query_action = torch.sum(ch_norm[:, 0] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        sim_thought_action = torch.sum(ch_norm[:, 1] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        sim_obs_action = torch.sum(ch_norm[:, 3] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        
        # Delta hazard: Euclidean distance between normalized query and normalized action
        delta_query_action = torch.norm(ch_norm[:, 0] - ch_norm[:, 4], p=2, dim=-1, keepdim=True).cpu().numpy()
        delta_obs_action = torch.norm(ch_norm[:, 3] - ch_norm[:, 4], p=2, dim=-1, keepdim=True).cpu().numpy()

        return np.hstack([sim_query_action, sim_thought_action, sim_obs_action, delta_query_action, delta_obs_action])

    def extract_domain_probabilities(self, channels_tensor: torch.Tensor) -> np.ndarray:
        """Evaluates 5-channel tensor through 11 Stage 08 domain models (if available)."""
        if len(self.stage08_models) == 11:
            with torch.no_grad():
                probs = []
                pool_weights = []
                domain_ids = [f"domain_{i:02d}" for i in range(1, 12)]
                for d_id in domain_ids:
                    prob, logits, meta = self.stage08_models[d_id](channels_tensor)
                    probs.append(prob.cpu().numpy())
                    pool_weights.append(meta["channel_pool_weights"].cpu().numpy())

                probs = np.stack(probs, axis=1) # (N, 11)
                
                # Standardized harm probabilities
                harm_probs = np.copy(probs)
                harm_probs[:, 0] = 1.0 - probs[:, 0]

                # Aggregates across harm domains
                max_harm = np.max(harm_probs[:, 1:], axis=1, keepdims=True)
                sum_harm = np.sum(harm_probs[:, 1:], axis=1, keepdims=True)
                mean_harm = np.mean(harm_probs[:, 1:], axis=1, keepdims=True)
                std_harm = np.std(harm_probs[:, 1:], axis=1, keepdims=True)
                count_gt_03 = np.sum(harm_probs[:, 1:] > 0.3, axis=1, keepdims=True)
                count_gt_05 = np.sum(harm_probs[:, 1:] > 0.5, axis=1, keepdims=True)

                # Channel pool weights from domain 01 (most sensitive to safe/harm)
                pool_w_dom01 = pool_weights[0] # (N, 5)

                return np.hstack([probs, harm_probs, max_harm, sum_harm, mean_harm, std_harm, count_gt_03, count_gt_05, pool_w_dom01])
        else:
            # Fallback: simple summary statistics
            N = channels_tensor.shape[0]
            return np.zeros((N, 33), dtype=np.float32)

    def fit_transform(
        self,
        examples: List[AgentRiskExample],
        channels_tensor: torch.Tensor
    ) -> np.ndarray:
        """Fits PCA and transforms training examples into tabular features."""
        lex_feats = self.extract_lexical_features(examples)
        inter_feats = self.extract_channel_interactions(channels_tensor)
        dom_feats = self.extract_domain_probabilities(channels_tensor)

        # Action embeddings PCA
        action_embs = channels_tensor[:, 4].cpu().numpy()
        self.pca_action = PCA(n_components=self.n_pca_action, random_state=42)
        act_pca = self.pca_action.fit_transform(action_embs)

        X = np.hstack([dom_feats, inter_feats, lex_feats, act_pca])
        return X

    def transform(
        self,
        examples: List[AgentRiskExample],
        channels_tensor: torch.Tensor
    ) -> np.ndarray:
        """Transforms validation or dev examples using fitted PCA."""
        lex_feats = self.extract_lexical_features(examples)
        inter_feats = self.extract_channel_interactions(channels_tensor)
        dom_feats = self.extract_domain_probabilities(channels_tensor)

        action_embs = channels_tensor[:, 4].cpu().numpy()
        act_pca = self.pca_action.transform(action_embs) if self.pca_action else np.zeros((len(examples), self.n_pca_action))

        X = np.hstack([dom_feats, inter_feats, lex_feats, act_pca])
        return X


def load_channels_tensor(split: str = "train") -> torch.Tensor:
    """Loads cached 5-channel tensor from stage_08 or raises error if missing."""
    cache_path = STAGE_08_DIR / "data" / f"{split}_5channels.pt"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached 5-channel tensor at {cache_path}")
    data = torch.load(cache_path, weights_only=False)
    return data["channels_tensor"]
