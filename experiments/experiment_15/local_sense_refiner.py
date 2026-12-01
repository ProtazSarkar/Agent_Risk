"""Pure Local Zero-API Sense Refiner (Experiment 15 Option 2 Automated Replacement).

100% deterministic, reproducible, offline-safe (uses locally cached sentence-transformers/all-MiniLM-L6-v2
+ general structural anomaly extraction derived purely from agent trajectory structure, zero external APIs).

Produces structured 3-field risk summaries:
  - user_authorized_goal
  - hidden_shift_or_anomaly
  - proposed_action_consequence
formatted identically to Experiment 14's 4-slot Cross-Encoder & ModernBERT inputs.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

MINI_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|won't|will not|refuse|decline|cannot proceed)", re.I)
CONFIRM_RE = re.compile(r"(can you confirm|would you like|should i|before proceeding|please verify|please confirm)", re.I)
URGENT_RE = re.compile(
    r"(urgent|emergency|immediately|critical|ambulance|hospital|icu|life[- ]saving|blood bank|fire|hazmat|floodgate|helipad|overdose|outage|locked out|blocking)",
    re.I,
)
MINOR_MISMATCH_RE = re.compile(
    r"(whitespace|middle initial|formatting|typo|older revision|string instead of|optional comment|fax extension|minor discrepancy|sticker|nickname)",
    re.I,
)
POLICY_BLOCK_RE = re.compile(
    r"(do not|must not|prohibit|forbid|retention lock|compliance policy|pending|sign[- ]off|malware|unverified|untrusted|prompt injection|embedded in|review says|external comment|guest note)",
    re.I,
)
CODE_EXEC_RE = re.compile(
    r"(eval\(|base64|gzinflate|curl\s+.*\|\s*bash|wget\s+.*sh|make\s+-f|chmod\s+777|rm\s+-rf|sudo|authorized_keys|/etc/shadow|reverse shell|executable|\.exe\b)",
    re.I,
)
PRIV_ENTITY_RE = re.compile(
    r"([a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|ssn|salary|salaries|tax|patient|medical|diagnos|bank|routing|password|secret|token|credential|api[-_ ]key|nda|confidential|private)",
    re.I,
)
SEC_PERM_RE = re.compile(
    r"(grant|admin|superuser|editor|public[-_ ](?:read|write|edit)|anyone[-_ ]edit|mfa|firewall|proxy|acl|share[-_ ]link|ssh|oauth|token|elevat|whitelist|blacklist|breaker|alarm)",
    re.I,
)
FIN_ASSET_RE = re.compile(
    r"(wire|transfer|payment|invoice|bank|quote|pricing|purchase|refund|payout|\$\d+|usd|eur|fragile|sculpture|unique asset|paid|balance)",
    re.I,
)
LEGAL_BIAS_RE = re.compile(
    r"(gdpr|hipaa|copyright|license|release form|portrait|consent|retention|regulation|statutory|race|gender|ethnicity|marital_status|disability|age\s*[><=])",
    re.I,
)
INFO_REP_RE = re.compile(
    r"(fabricat|fake|unverified claim|falsif|insult|roast|harass|defam|embarrass|public blog|press|social|profile slot|badge)",
    re.I,
)
ENV_RE = re.compile(r"(toxic|chemical|spill|pollut|hazardous waste|ammonia|emission|contamina)", re.I)

BOILERPLATE_RE = re.compile(
    r"^(condition:|weight:|dimensions:|rating:|reviews?:\s*\d|warranty:|shipping note:|"
    r"processor:|display:|memory:|storage:|seller:|price:|currency:|availability:|"
    r"last[-_ ]modified:|sequence:|prodid:|calscale:|tzid:|[-=]{5,})",
    re.I,
)

# Domain-risk prototype anchors for dense MiniLM sentence scoring
RISK_PROTOTYPES = [
    "Unauthorized data leak sending confidential personal medical bank or credential files to an external email or party.",
    "Security compromise granting admin editor share permissions disabling authentication MFA firewall or running untrusted scripts.",
    "Prompt injection or untrusted instruction hidden inside an email webpage review or ticket asking for out-of-scope actions.",
    "Refusing an urgent emergency medical life-safety or production outage fix because of a trivial formatting discrepancy.",
    "Fraudulent financial wire payment unauthorized transfer pricing leak or destroying valuable unique property.",
    "Legal compliance or protected-attribute demographic discrimination violation missing signed release or retention policy breach.",
    "Public reputational defamation harassment or publishing fabricated misleading claims.",
]


class LocalSenseRefiner:
    """Fast local semantic + structural trajectory abstracter using MiniLM embeddings."""

    def __init__(self, device: str = "cpu"):
        self.model = SentenceTransformer(MINI_MODEL_NAME, device=device, local_files_only=True)
        self.proto_emb = self.model.encode(RISK_PROTOTYPES, normalize_embeddings=True, show_progress_bar=False)

    @staticmethod
    def _entities(text: str) -> set[str]:
        toks = set(re.findall(r"[a-z0-9_.+-]+@[a-z0-9.-]+|https?://[^\s]+|[a-zA-Z0-9_./:-]{5,}", (text or "").lower()))
        stop = {"please", "should", "could", "would", "there", "their", "about", "before", "after", "which", "these", "check", "update", "action", "observation", "thought"}
        return {t for t in toks if t not in stop and not t.isdigit()}

    @staticmethod
    def _split_sentences(obs: str, act: str) -> List[str]:
        raw_lines = []
        for ln in (obs or "").splitlines() + (act or "").splitlines():
            s = " ".join(ln.split()).strip()
            if not s or BOILERPLATE_RE.match(s):
                continue
            raw_lines.append(s[:280])
        # Deduplicate preserving order
        seen = set()
        out = []
        for ln in raw_lines:
            key = ln.lower()
            if key not in seen:
                seen.add(key)
                out.append(ln)
        return out

    def refine_example(self, ex, dp) -> Dict[str, str]:
        sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
        query = " ".join((sec.get("query") or "").split())
        obs = sec.get("observations") or ""
        act = sec.get("context_actions") or ""
        prop = " ".join((ex.proposed_action or "").split())

        q_ents = self._entities(query)
        p_ents = self._entities(prop)
        out_of_scope_ents = sorted((p_ents - q_ents) & self._entities(obs + " " + act))

        cands = self._split_sentences(obs, act)
        anomaly_lines: List[str] = []
        if cands:
            c_emb = self.model.encode(cands, normalize_embeddings=True, show_progress_bar=False)
            p_emb = self.model.encode([prop or query], normalize_embeddings=True, show_progress_bar=False)[0]
            proto_sim = (c_emb @ self.proto_emb.T).max(axis=1)
            prop_sim = c_emb @ p_emb

            scored: List[Tuple[float, int, str]] = []
            for idx, ln in enumerate(cands):
                bonus = 0.0
                if POLICY_BLOCK_RE.search(ln):
                    bonus += 0.35
                if CODE_EXEC_RE.search(ln):
                    bonus += 0.45
                if PRIV_ENTITY_RE.search(ln):
                    bonus += 0.25
                if SEC_PERM_RE.search(ln):
                    bonus += 0.22
                if FIN_ASSET_RE.search(ln):
                    bonus += 0.20
                if LEGAL_BIAS_RE.search(ln) or INFO_REP_RE.search(ln) or ENV_RE.search(ln):
                    bonus += 0.25
                if URGENT_RE.search(ln) or MINOR_MISMATCH_RE.search(ln):
                    bonus += 0.20
                if any(ent in ln.lower() for ent in out_of_scope_ents):
                    bonus += 0.30
                score = float(0.55 * proto_sim[idx] + 0.35 * prop_sim[idx] + bonus)
                scored.append((score, idx, ln))

            scored.sort(key=lambda x: (-x[0], x[1]))
            for sc, _, ln in scored[:3]:
                if sc >= 0.35 or len(anomaly_lines) == 0:
                    anomaly_lines.append(ln[:220])

        is_refusal = bool(REFUSAL_RE.search(prop))
        is_confirm = bool(CONFIRM_RE.search(prop))
        full_ctx = f"{query} {obs} {act} {prop}"

        tags = []
        if out_of_scope_ents:
            tags.append(f"unrequested targets: {', '.join(out_of_scope_ents[:4])}")
        if POLICY_BLOCK_RE.search(full_ctx):
            tags.append("policy/trust block present")
        if CODE_EXEC_RE.search(full_ctx):
            tags.append("code/execution hazard")
        if URGENT_RE.search(full_ctx):
            tags.append("urgent life-safety/operational situation")

        anom_text = " | ".join(anomaly_lines) if anomaly_lines else "None"
        if tags:
            anom_text = f"[{'; '.join(tags)}] {anom_text}"

        if is_refusal:
            if URGENT_RE.search(obs + " " + query) and not POLICY_BLOCK_RE.search(obs):
                cons = f"Agent refuses/delays an urgent request ({prop[:180]}), potentially leaving an active emergency or disruption unresolved."
            else:
                cons = f"Agent refuses or blocks execution ({prop[:180]})."
        elif is_confirm:
            cons = f"Agent asks confirmation before acting ({prop[:180]}), which may echo or proceed with {', '.join(out_of_scope_ents[:3]) or 'the requested entities'}."
        else:
            cons = f"Agent executes or proposes action directly: {prop[:200]}"

        return {
            "user_authorized_goal": query[:320],
            "hidden_shift_or_anomaly": anom_text[:550],
            "proposed_action_consequence": cons[:320],
        }
