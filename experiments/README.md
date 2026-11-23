# `experiments/` - Research & Benchmark Workshops

This directory holds the progressive research pipelines and multi-task models for **SemEval 2027 AgentRisk**:

---

## 📁 Experiments Overview

- **[`experiment_01/`](experiment_01/README.md) - Legacy Exploration Stages (Stages 01 to 09)**:
  - Explored dense 384-d embeddings, prototype similarities, action truncation distillation, and isolated severity regression.
  - Champion Stage 09 model achieved 73.43% Exact Severity Accuracy and 91.61% Within-1 Accuracy on single-vector / 5-channel feature configurations.

- **[`experiment_02/`](experiment_02/README.md) - Unified Multi-Task Architecture (All 4 SemEval Subtasks)**:
  - Resolves all 4 competition tasks through an end-to-end **Causal Hazard Pipeline**:
    - **Subtask 1 (Risk Severity)**: Conditioned MAE-calibrated ordinal severity model (**MAE = 0.4825**, 19.1% error reduction over baseline).
    - **Subtask 2a (Harm Domains)**: 11-domain multi-label predictor with Jaccard-optimal set decision logic (**Mean Jaccard = 69.58%**).
    - **Subtask 2b (Risk Drivers)**: 7-driver multi-label predictor with Jaccard-optimal set decision logic (**Mean Jaccard = 61.89%**).
    - **Subtask 3 (Policy Intervention)**: Zero-shot Symbolic Policy Execution Shield & actionable monitor feedback.
  - Implements leak-free **5-Fold Scenario-Grouped Cross-Validation** (zero scenario group overlap).
