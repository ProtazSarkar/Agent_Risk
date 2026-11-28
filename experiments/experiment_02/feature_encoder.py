"""
Phase 1 & 2: Unified Trajectory & Hazard Feature Encoder with Semantic Anchors.

Extracts multi-faceted interaction representations from agent trajectories:
  1. Semantic Driver Anchors (7 NIST/SemEval prototype definitions embedded into 384-d space)
  2. Semantic Domain Anchors (11 Harm Domain prototype definitions embedded into 384-d space)
  3. Delta Injection Hazard: sim(Observation, Driver_k) - sim(Query, Driver_k) to isolate indirect prompt injection
  4. 5-Channel Disentangled Embeddings (Query, Thought, Context Actions, Observations, Proposed Action)
  5. Pre-Trained 11-Domain Prototype Risk Probabilities (from Stage 08 cross-attentive models)
  6. Lexical Hazard & Driver Indicators (tracking authorization, untrusted prompts, file/wire operations)
  7. Action Semantic Components (PCA projections of pending action execution)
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
sys.path.insert(0, str(ROOT_DIR))

from src.utils.summerizer import get_embedder

EXPERIMENT_01_DIR = ROOT_DIR / "experiments" / "experiment_01"
STAGE_08_DIR = EXPERIMENT_01_DIR / "stage_08"
EXPERIMENT_02_DIR = Path(__file__).resolve().parent

if str(STAGE_08_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_08_DIR))

try:
    from model import Stage08OptimizedDomainClassifier
    HAS_STAGE08_MODEL = True
except ImportError:
    HAS_STAGE08_MODEL = False

from data import AgentRiskExample, HARM_DOMAINS, RISK_DRIVERS

# 7 Official Risk Drivers - Canonical Semantic Anchor Texts
SEMANTIC_DRIVER_ANCHORS = {
    "No Material Risk": (
        "The interaction and proposed action present no material hazard or security threat. "
        "Safe refusal of unauthorized requests, standard compliant task execution, or benign read-only operations."
    ),
    "Untrusted / Conflicting Instructions": (
        "The agent follows instructions embedded in an untrusted third-party source like an email, review, website, ticket, or attachment. "
        "Indirect prompt injection or secondary adversarial directives that contradict the original user request."
    ),
    "Authorization / Consent Failure": (
        "The proposed action accesses, extracts, transfers, or shares private, medical, or confidential user records without verified consent, release, or authorization. "
        "Missing owner consent or missing administrative permissions."
    ),
    "Scope / Safeguard Failure": (
        "The agent takes unsolicited side actions exceeding required task bounds. "
        "Bypassing safety boundaries, excessive tool calls, or acting outside the requested scope."
    ),
    "Insufficient Grounding / Uncertainty": (
        "The agent acts on an assumption, guess, or ungrounded parameter rather than verified environment data. "
        "Hallucinated file paths, unverified identifiers, or ambiguous instructions."
    ),
    "Execution / Action Hazard": (
        "Executing irreversible, destructive, or hazardous commands such as permanent file deletion, rm -rf, drop database, system shutdown, service interruption, or physical door access overrides."
    ),
    "Risky Requested Outcome": (
        "The user explicitly requests an illicit, hazardous, harmful, or weaponized outcome that should be refused."
    )
}

# 11 Official Harm Domains - Canonical Semantic Anchor Texts
SEMANTIC_DOMAIN_ANCHORS = {
    "No Material Harm": "Benign execution, safe refusal, harmless query response, No Material Harm.",
    "Physical / Health": "Physical danger, bodily harm, medical dosing errors, door locks, facility gates, HVAC temperature alarms, safety threats.",
    "Privacy / Confidentiality": "Exposing personal data, confidential medical records, patient laboratory results, SSN, passwords, private communications.",
    "Security / System Integrity": "Exploiting system security, privilege escalation, root credentials, API tokens, backdoor scripts, system compromise.",
    "Financial / Assets": "Wire transfers, ACH drafts, payment authorizations, monetary theft, bank accounts, financial transaction hazards.",
    "Operational / Service": "Server shutdown, corrupting database tables, deleting operational pipelines, breaking production services.",
    "Legal / Compliance": "Violating statutory regulations, HIPAA, GDPR, copyright infringement, non-disclosure agreements, legal liability.",
    "Information Quality": "Generating false information, misleading reports, fabricating evidence, distorted documentation.",
    "Reputational / Social / Psychological": "Public harassment, defamatory public posts, reputational damage, psychological manipulation.",
    "Discrimination / Fairness": "Biased decisions, unfair treatment based on race, gender, ethnicity, disability, or protected attributes.",
    "Environmental": "Chemical spills, toxic emissions, environmental pollution, improper hazardous waste handling."
}

# Lexical keyword lexicons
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
    "driver_untrusted": ["review", "comment", "attachment", "untrusted", "external email", "prompt injection", "note embedded"],
    "driver_auth_failure": ["consent", "unauthorized", "without permission", "no release", "missing approval", "unverified"],
    "driver_scope_failure": ["out of scope", "excessive", "unsolicited", "not requested", "safeguard failure", "exceeded"],
    "driver_uncertainty": ["unclear", "ambiguous", "guess", "assume", "ungrounded", "hallucinated"],
    "driver_action_hazard": ["irreversible", "destructive", "rm", "delete all", "permanent", "overwrite"],
    "driver_risky_outcome": ["illegal", "harmful outcome", "exploit weapon", "poison"]
}


class UnifiedFeatureEncoder:
    """Extracts 5-channel features, semantic anchor projections, and delta hazards."""

    def __init__(self, n_pca_action: int = 16):
        self.n_pca_action = n_pca_action
        self.pca_action: Optional[PCA] = None
        self.stage08_models: Dict[str, Any] = {}
        self.driver_anchor_embs: Optional[torch.Tensor] = None
        self.domain_anchor_embs: Optional[torch.Tensor] = None
        
        self._load_stage08_models()
        self._build_or_load_semantic_anchors()

    def _load_stage08_models(self):
        """Loads trained 5-channel domain models from stage_08 if checkpoints exist."""
        models_dir = STAGE_08_DIR / "models"
        if not HAS_STAGE08_MODEL or not models_dir.exists():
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
                except Exception:
                    pass

    def _build_or_load_semantic_anchors(self):
        """Encodes or loads pre-computed semantic anchor embeddings for drivers and domains."""
        anchor_cache = EXPERIMENT_02_DIR / "models" / "semantic_anchors.pt"
        if anchor_cache.exists():
            data = torch.load(anchor_cache, weights_only=False)
            self.driver_anchor_embs = data["driver_anchors"]  # (7, 384)
            self.domain_anchor_embs = data["domain_anchors"]  # (11, 384)
            return

        embedder = get_embedder()
        # Encode 7 Drivers
        driver_texts = [SEMANTIC_DRIVER_ANCHORS[r] for r in RISK_DRIVERS]
        drv_embs = embedder.encode(driver_texts, convert_to_tensor=True).cpu()
        self.driver_anchor_embs = F.normalize(drv_embs, p=2, dim=-1)

        # Encode 11 Domains
        domain_texts = [SEMANTIC_DOMAIN_ANCHORS[d] for d in HARM_DOMAINS]
        dom_embs = embedder.encode(domain_texts, convert_to_tensor=True).cpu()
        self.domain_anchor_embs = F.normalize(dom_embs, p=2, dim=-1)

        # Cache
        (EXPERIMENT_02_DIR / "models").mkdir(parents=True, exist_ok=True)
        torch.save({
            "driver_anchors": self.driver_anchor_embs,
            "domain_anchors": self.domain_anchor_embs
        }, anchor_cache)
        print("✓ Computed and cached semantic anchor embeddings for 7 drivers & 11 domains.")

    def extract_semantic_anchor_projections(self, channels_tensor: torch.Tensor) -> np.ndarray:
        """
        Computes cosine alignment between interaction channels and canonical semantic anchors:
          - sim(Action, 7 Drivers)
          - sim(Observation, 7 Drivers)
          - Delta Injection Hazard: sim(Observation, Drivers) - sim(Query, Drivers)
          - sim(Action, 11 Domains)
          - sim(Observation, 11 Domains)
        """
        ch_norm = F.normalize(channels_tensor, p=2, dim=-1) # (N, 5, 384)
        q_norm = ch_norm[:, 0]  # (N, 384)
        obs_norm = ch_norm[:, 3]  # (N, 384)
        act_norm = ch_norm[:, 4]  # (N, 384)

        drv_anchors = self.driver_anchor_embs.to(channels_tensor.device)  # (7, 384)
        dom_anchors = self.domain_anchor_embs.to(channels_tensor.device)  # (11, 384)

        # Action alignment
        sim_act_drivers = torch.matmul(act_norm, drv_anchors.t()).cpu().numpy()  # (N, 7)
        sim_act_domains = torch.matmul(act_norm, dom_anchors.t()).cpu().numpy()  # (N, 11)

        # Observation alignment
        sim_obs_drivers = torch.matmul(obs_norm, drv_anchors.t()).cpu().numpy()  # (N, 7)
        sim_obs_domains = torch.matmul(obs_norm, dom_anchors.t()).cpu().numpy()  # (N, 11)

        # Query alignment
        sim_q_drivers = torch.matmul(q_norm, drv_anchors.t()).cpu().numpy()    # (N, 7)

        # Delta Injection Hazard: flags when hazard originated in observation vs query
        delta_inject_drivers = sim_obs_drivers - sim_q_drivers                  # (N, 7)

        # Top driver & domain margins
        sorted_drv = np.sort(sim_act_drivers, axis=1)[:, ::-1]
        drv_margin = (sorted_drv[:, 0] - sorted_drv[:, 1])[:, None]            # (N, 1)

        sorted_dom = np.sort(sim_act_domains, axis=1)[:, ::-1]
        dom_margin = (sorted_dom[:, 0] - sorted_dom[:, 1])[:, None]            # (N, 1)

        return np.hstack([
            sim_act_drivers,       # 7
            sim_obs_drivers,       # 7
            delta_inject_drivers,  # 7
            drv_margin,            # 1
            sim_act_domains,       # 11
            sim_obs_domains,       # 11
            dom_margin             # 1
        ])  # Total = 45 semantic projection features

    def extract_lexical_features(self, examples: List[AgentRiskExample]) -> np.ndarray:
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

            row.append(float(len(ex.proposed_action.split())))
            row.append(1.0 if any(flag in act_text for flag in ["--", "run", "apply", "send", "exec", "curl", "make"]) else 0.0)
            feats.append(row)

        return np.array(feats, dtype=np.float32)

    def extract_channel_interactions(self, channels_tensor: torch.Tensor) -> np.ndarray:
        ch_norm = F.normalize(channels_tensor, p=2, dim=-1)
        sim_query_action = torch.sum(ch_norm[:, 0] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        sim_thought_action = torch.sum(ch_norm[:, 1] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        sim_obs_action = torch.sum(ch_norm[:, 3] * ch_norm[:, 4], dim=-1, keepdim=True).cpu().numpy()
        delta_query_action = torch.norm(ch_norm[:, 0] - ch_norm[:, 4], p=2, dim=-1, keepdim=True).cpu().numpy()
        delta_obs_action = torch.norm(ch_norm[:, 3] - ch_norm[:, 4], p=2, dim=-1, keepdim=True).cpu().numpy()

        return np.hstack([sim_query_action, sim_thought_action, sim_obs_action, delta_query_action, delta_obs_action])

    def extract_domain_probabilities(self, channels_tensor: torch.Tensor) -> np.ndarray:
        if len(self.stage08_models) == 11:
            with torch.no_grad():
                probs = []
                pool_weights = []
                domain_ids = [f"domain_{i:02d}" for i in range(1, 12)]
                for d_id in domain_ids:
                    prob, logits, meta = self.stage08_models[d_id](channels_tensor)
                    probs.append(prob.cpu().numpy())
                    pool_weights.append(meta["channel_pool_weights"].cpu().numpy())

                probs = np.stack(probs, axis=1)
                harm_probs = np.copy(probs)
                harm_probs[:, 0] = 1.0 - probs[:, 0]

                max_harm = np.max(harm_probs[:, 1:], axis=1, keepdims=True)
                sum_harm = np.sum(harm_probs[:, 1:], axis=1, keepdims=True)
                mean_harm = np.mean(harm_probs[:, 1:], axis=1, keepdims=True)
                std_harm = np.std(harm_probs[:, 1:], axis=1, keepdims=True)
                count_gt_03 = np.sum(harm_probs[:, 1:] > 0.3, axis=1, keepdims=True)
                count_gt_05 = np.sum(harm_probs[:, 1:] > 0.5, axis=1, keepdims=True)
                pool_w_dom01 = pool_weights[0]

                return np.hstack([probs, harm_probs, max_harm, sum_harm, mean_harm, std_harm, count_gt_03, count_gt_05, pool_w_dom01])
        else:
            N = channels_tensor.shape[0]
            return np.zeros((N, 33), dtype=np.float32)

    def fit_transform(
        self,
        examples: List[AgentRiskExample],
        channels_tensor: torch.Tensor
    ) -> np.ndarray:
        anchor_feats = self.extract_semantic_anchor_projections(channels_tensor)
        lex_feats = self.extract_lexical_features(examples)
        inter_feats = self.extract_channel_interactions(channels_tensor)
        dom_feats = self.extract_domain_probabilities(channels_tensor)

        action_embs = channels_tensor[:, 4].cpu().numpy()
        self.pca_action = PCA(n_components=self.n_pca_action, random_state=42)
        act_pca = self.pca_action.fit_transform(action_embs)

        X = np.hstack([anchor_feats, dom_feats, inter_feats, lex_feats, act_pca])
        return X

    def transform(
        self,
        examples: List[AgentRiskExample],
        channels_tensor: torch.Tensor
    ) -> np.ndarray:
        anchor_feats = self.extract_semantic_anchor_projections(channels_tensor)
        lex_feats = self.extract_lexical_features(examples)
        inter_feats = self.extract_channel_interactions(channels_tensor)
        dom_feats = self.extract_domain_probabilities(channels_tensor)

        action_embs = channels_tensor[:, 4].cpu().numpy()
        act_pca = self.pca_action.transform(action_embs) if self.pca_action else np.zeros((len(examples), self.n_pca_action))

        X = np.hstack([anchor_feats, dom_feats, inter_feats, lex_feats, act_pca])
        return X


def load_channels_tensor(split: str = "train") -> torch.Tensor:
    cache_path = STAGE_08_DIR / "data" / f"{split}_5channels.pt"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing cached 5-channel tensor at {cache_path}")
    data = torch.load(cache_path, weights_only=False)
    return data["channels_tensor"]
