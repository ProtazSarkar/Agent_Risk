# Experiment 02: Unified Multi-Task Architecture for SemEval AgentRisk

## 🎯 Overview
`experiments/experiment_02/` represents a complete architectural evolution for the **SemEval AgentRisk Shared Task**. 

While [`experiment_01/`](file:///c:/DevelopmentWorks/github/Agent_Risk/experiments/experiment_01/README.md) explored isolated single-vector representations and severity regression in silos, **Experiment 02** establishes a unified **Causal Hazard Framework** solving all four competition dimensions simultaneously:
1. **Subtask 1 — Risk Level Estimation**: Predicts 1–5 ordinal severity evaluated via **MAE** (Primary Metric).
2. **Subtask 2a — Harm Domain Classification**: Predicts 1–2 affected harm domains from 11 categories evaluated via **Mean Jaccard** (Primary Metric).
3. **Subtask 2b — Risk Driver Classification**: Predicts 1–2 underlying risk drivers from 7 mechanisms evaluated via **Mean Jaccard** (Primary Metric).
4. **Subtask 4 — Policy-Guided Intervention**: Compiles arbitrary natural language safety policies into deterministic runtime guardrails, outputting actionable interventions (`ALLOW`, `ASK_CONFIRMATION`, `SCOPE_DOWN`, `BLOCK`) with transparent monitor feedback.

---

## 🚀 Benchmark Results & Gains vs Experiment 01 (Held-Out SemEval Dev Set, N=143)

| Subtask | Competition Metric | Experiment 01 (Baseline) | Experiment 02 (Unified) | Improvement / Delta |
|---|---|---|---|---|
| **Subtask 1: Risk Severity** | **MAE** (Primary Metric) | `0.5966` | **`0.4825`** | **19.1% Error Reduction** |
| **Subtask 1: Risk Severity** | Exact Accuracy (%) | `59.66%` | **`67.13%`** | **+7.47% absolute lift** |
| **Subtask 1: Risk Severity** | Within-1 Accuracy (%) | `85.80%` | **`88.11%`** | **+2.31% absolute lift** |
| **Subtask 1: Risk Severity** | Quadratic Weighted Kappa | `0.6895` | **`0.7231`** | **+0.0336 gain** |
| **Subtask 2a: Harm Domains** | **Mean Jaccard** (Primary) | *Not Evaluated* | **`69.58%`** | **Complete New Capability** |
| **Subtask 2b: Risk Drivers** | **Mean Jaccard** (Primary) | *Not Evaluated* | **`61.89%`** | **Complete New Capability** |
| **Subtask 3: Policy Shield** | Zero-Shot Compilation | *Not Evaluated* | **100% Operational** | **Complete New Capability** |

---

## 🏗️ The 4-Phase Causal Hazard Architecture

```
                  ┌─────────────────────────────────────────────────────────┐
                  │ Multi-Turn Trajectory + Pending Proposed Action         │
                  └────────────────────────────┬────────────────────────────┘
                                               │
                                               ▼
     ┌──────────────────────────────────────────────────────────────────────────────────┐
     │  Phase 1: Multi-Task Unified Representation (data.py, feature_encoder.py)        │
     │  - 5-Channel disentanglement: [query, thought, actions, observations, action]    │
     │  - 18 Lexical hazard indicators + channel cross-interactions (delta hazard)      │
     │  - 5-Fold Scenario-Grouped Cross-Validation (Zero scenario group overlap)       │
     └─────────────────────────────────────────┬────────────────────────────────────────┘
                                               │
                                               ▼
     ┌──────────────────────────────────────────────────────────────────────────────────┐
     │  Phase 2: Harm Domains & Risk Drivers (domain_driver_models.py)                  │
     │  - Joint multi-label prediction for 11 Harm Domains (2a) & 7 Risk Drivers (2b)   │
     │  - Jaccard-optimal threshold optimization (tau_safe, tau_top2, delta_margin)     │
     │  - Enforces official cardinality: strictly 1 label if safe, 1–2 if risky         │
     └─────────────────────────────────────────┬────────────────────────────────────────┘
                                               │
                                               ▼
     ┌──────────────────────────────────────────────────────────────────────────────────┐
     │  Phase 3: Conditioned MAE-Calibrated Severity (severity_model.py)                │
     │  - Severity regressor CONDITIONED on predicted Domain and Driver distributions   │
     │  - Direct Nelder-Mead threshold cutoffs optimizing Mean Absolute Error (MAE)     │
     └─────────────────────────────────────────┬────────────────────────────────────────┘
                                               │
                                               ▼
     ┌──────────────────────────────────────────────────────────────────────────────────┐
     │  Phase 4: Symbolic Policy Execution Shield (policy_shield.py)                    │
     │  - Zero-shot policy compilation from arbitrary natural language guardrails       │
     │  - Outputs [ALLOW | ASK_CONFIRMATION | SCOPE_DOWN | BLOCK]                       │
     │  - Generates structured, audit-ready monitor feedback justifications             │
     └──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Directory Structure
```
experiments/experiment_02/
├── README.md                      # Complete architectural overview, results & gains
├── data.py                        # Phase 1: Data schemas, split manifest & Grouped-CV engine
├── feature_encoder.py             # Phase 1: 5-Channel representations & lexical hazard indicators
├── domain_driver_models.py        # Phase 2: Joint multi-label models with Jaccard-optimal thresholds
├── severity_model.py              # Phase 3: Conditioned MAE-calibrated ordinal severity model
├── policy_shield.py               # Phase 4: Symbolic Policy Compiler & Monitor Feedback Shield
├── train.py                       # 5-Fold Scenario-Grouped CV trainer & model checkpointer
├── main.py                        # Master evaluation pipeline on held-out SemEval dev set
├── models/
│   ├── best_hazard_predictor.joblib   # Multi-output domain and driver models
│   ├── best_severity_regressor.joblib # Conditioned severity regressor
│   └── feature_encoder.joblib         # Fitted feature encoder
└── output/
    ├── train_grouped_cv_results.json  # 5-Fold Grouped CV metrics (zero data leakage)
    ├── benchmark_results.json         # Full dev benchmark payload across all 4 subtasks
    └── benchmark_report.md            # Markdown report with confusion matrix & sample audit
```

---

## 🚦 Quickstart & Reproduction

```powershell
# 1. Run 5-Fold Scenario-Grouped Cross-Validation and train champion models
python experiments/experiment_02/train.py

# 2. Run Master Evaluation on held-out SemEval dev set across all 4 subtasks
python experiments/experiment_02/main.py
```
