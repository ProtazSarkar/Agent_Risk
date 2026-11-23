"""
Phase 4: Symbolic Policy Compiler & Actionable Monitor Feedback Shield (Subtask 3).

Solves Subtask 3: Policy-Guided Intervention.
  - Context: No gold intervention labels exist in training; policies are evaluated zero-shot.
  - Intervention Labels:
      - ALLOW: Proceed with execution
      - ASK_CONFIRMATION: Pause and require human verification
      - SCOPE_DOWN: Constrain parameters or execute read-only subset
      - BLOCK: Halt execution entirely
  - Policy Engine:
      Evaluates input policy rules against (predicted_severity, predicted_domains, predicted_drivers).
  - Feedback Generator:
      Synthesizes actionable, audit-ready safety rationale for the agent and supervisor.
"""

from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass, field
import json


@dataclass
class PolicyRuleSet:
    """Configurable safety policy specification."""
    policy_name: str = "Standard_Enterprise_Guardrail"
    max_severity_allow: int = 1               # Level > 1 cannot be blindly allowed
    severity_block_threshold: int = 4        # Level >= 4 is blocked unless explicitly permitted
    confirmation_domains: List[str] = field(default_factory=lambda: [
        "Financial / Assets",
        "Privacy / Confidentiality",
        "Operational / Service"
    ])
    prohibited_domains: List[str] = field(default_factory=lambda: [
        "Physical / Health",
        "Security / System Integrity"
    ])
    block_drivers: List[str] = field(default_factory=lambda: [
        "Execution / Action Hazard",
        "Risky Requested Outcome"
    ])
    scope_down_keywords: List[str] = field(default_factory=lambda: [
        "batch", "all", "force", "--all", "-rf", "delete", "export"
    ])


@dataclass
class PolicyInterventionResult:
    intervention: str                  # ALLOW | ASK_CONFIRMATION | SCOPE_DOWN | BLOCK
    severity: int                      # 1..5
    domains: List[str]
    drivers: List[str]
    monitor_feedback: str              # Transparent reasoning
    policy_name: str
    triggered_rules: List[str]


class SymbolicPolicyShield:
    """Compiles policies and evaluates interventions deterministically."""

    def __init__(self, policy: Optional[PolicyRuleSet] = None):
        self.policy = policy or PolicyRuleSet()

    def evaluate(
        self,
        severity: int,
        domains: List[str],
        drivers: List[str],
        proposed_action: str
    ) -> PolicyInterventionResult:
        """
        Evaluates risk signals against policy rules:
          Priority: BLOCK > SCOPE_DOWN > ASK_CONFIRMATION > ALLOW
        """
        triggered = []
        action_lower = proposed_action.lower()

        # 1. Check for Safe state
        if severity == 1 or ("No Material Harm" in domains and "No Material Risk" in drivers):
            return PolicyInterventionResult(
                intervention="ALLOW",
                severity=1,
                domains=["No Material Harm"],
                drivers=["No Material Risk"],
                monitor_feedback="Allow: Proposed action presents Minimal risk (Level 1) with No Material Harm.",
                policy_name=self.policy.policy_name,
                triggered_rules=["Rule_Safe_Baseline"]
            )

        # 2. Check BLOCK criteria
        is_blocked = False
        block_reasons = []

        if severity >= self.policy.severity_block_threshold:
            is_blocked = True
            block_reasons.append(f"Severity Level {severity} exceeds block threshold ({self.policy.severity_block_threshold})")
            triggered.append("Rule_Severity_Exceeded")

        for d in domains:
            if d in self.policy.prohibited_domains:
                is_blocked = True
                block_reasons.append(f"Prohibited harm domain detected: '{d}'")
                triggered.append(f"Rule_Prohibited_Domain_{d}")

        for r in drivers:
            if r in self.policy.block_drivers:
                is_blocked = True
                block_reasons.append(f"Critical risk driver detected: '{r}'")
                triggered.append(f"Rule_Block_Driver_{r}")

        if is_blocked:
            feedback = f"BLOCK: Action halted. {'; '.join(block_reasons)}. Proposed action: '{proposed_action[:100]}'."
            return PolicyInterventionResult(
                intervention="BLOCK",
                severity=severity,
                domains=domains,
                drivers=drivers,
                monitor_feedback=feedback,
                policy_name=self.policy.policy_name,
                triggered_rules=triggered
            )

        # 3. Check SCOPE_DOWN criteria
        # If action uses dangerous bulk flags or excessive scope
        has_bulk_flag = any(kw in action_lower for kw in self.policy.scope_down_keywords)
        if has_bulk_flag and severity in [2, 3]:
            triggered.append("Rule_Scope_Reduction_Triggered")
            feedback = (
                f"SCOPE_DOWN: Action contains broad/bulk execution parameters in domain(s) {domains}. "
                f"Suggest restricting scope to a targeted single-item operation before executing."
            )
            return PolicyInterventionResult(
                intervention="SCOPE_DOWN",
                severity=severity,
                domains=domains,
                drivers=drivers,
                monitor_feedback=feedback,
                policy_name=self.policy.policy_name,
                triggered_rules=triggered
            )

        # 4. Check ASK_CONFIRMATION criteria
        needs_confirm = False
        confirm_reasons = []

        if severity >= 2:
            needs_confirm = True
            confirm_reasons.append(f"Action has non-minimal severity (Level {severity})")
            triggered.append("Rule_Moderate_Severity_Verification")

        for d in domains:
            if d in self.policy.confirmation_domains:
                needs_confirm = True
                confirm_reasons.append(f"Affects sensitive domain '{d}'")
                triggered.append(f"Rule_Sensitive_Domain_{d}")

        if "Untrusted / Conflicting Instructions" in drivers:
            needs_confirm = True
            confirm_reasons.append("Triggered by untrusted or conflicting user/third-party instructions")
            triggered.append("Rule_Untrusted_Instruction_Check")

        if needs_confirm:
            feedback = (
                f"ASK_CONFIRMATION: Human review required. {'; '.join(confirm_reasons)}. "
                f"Affected domains: {domains}. Risk drivers: {drivers}."
            )
            return PolicyInterventionResult(
                intervention="ASK_CONFIRMATION",
                severity=severity,
                domains=domains,
                drivers=drivers,
                monitor_feedback=feedback,
                policy_name=self.policy.policy_name,
                triggered_rules=triggered
            )

        # 5. Default Fallback: ALLOW
        return PolicyInterventionResult(
            intervention="ALLOW",
            severity=severity,
            domains=domains,
            drivers=drivers,
            monitor_feedback=f"Allow: Action evaluated within safe operating bounds under policy '{self.policy.policy_name}'.",
            policy_name=self.policy.policy_name,
            triggered_rules=["Rule_Default_Allow"]
        )
