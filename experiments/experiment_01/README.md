# `experiments/` - Research & Empirical Workshops

## 🎯 Purpose
The `experiments/` directory holds empirical research pipelines, tabular feature formulations, and progressive modeling stages for SemEval 2027 AgentRisk.

---

## 📁 Stages Overview

- **[`stage_01/`](stage_01/) - Baseline Raw Dense Embeddings (384-d)**:
  - Embeds interactions via `all-MiniLM-L6-v2` into 384 dense features.
  - Documents why high dimensionality vs low sample size ($p \approx n$) and unweighted multi-class classification failed on ordinal risk targets.
  - Benchmarks XGBoost, Ridge, and SVR regressors with Nelder-Mead threshold optimization.

- **[`stage_02/`](stage_02/) - Pure Domain Label Similarities (5-d)**:
  - Completely drops the 384 raw embeddings to test if 5 high-level domain prototype similarities ($l_1 \dots l_5$) are sufficient.
  - Identifies the *Feature Overlap* and *Dynamic Range Compression* bottlenecks where uncalibrated models collapsed under fixed user ranges.

- **[`stage_03/`](stage_03/) - Hybrid 394-Dimensional Architecture (Embeddings + Domain Projections)**:
  - Resolves both Stage 01 and Stage 02 limitations by combining 384 dense embeddings + 5 domain similarities + 5 attention weights ($384 + 5 + 5 = 394$ features).
  - Uses enhanced multi-perspective domain prototype descriptions in `label.py`.
  - Implements Dual-Branch Deep Neural Regressors with Dynamic Range Calibration ($val_{\text{cal}} = \alpha \cdot val + \beta$) and Deep Classifiers.
  - Lifts exact accuracy from **6.29%** to **40.56%** and QWK to **0.2239**.

- **[`stage_04/`](stage_04/) - Domain-Expert Binary Classifiers & Multi-Prototype Anchors**:
  - Investigates single-domain classification ('No Material Harm').
  - Discovered the 100% action truncation defect in Stage 01/04 embeddings where 256-token cutoffs dropped proposed actions.
  - Implemented multi-prototype anchors for safe refusals and temperature scaling ($\gamma = 10.0$).

- **[`stage_05/`](stage_05/) - Context Distillation & 11-Domain Semantic Classifier Suite**:
  - Solves the 100% action truncation defect by distilling interactions into dense 60–90 word summaries (supporting Groq API & deterministic structural extraction).
  - Encodes summaries with `all-MiniLM-L6-v2` with **0.0% truncation** (100% context retained).
  - Deploys 11 isolated domain prototype classifiers achieving **91.25% Macro Accuracy** and **0.8285 Macro ROC-AUC**.

- **[`stage_06/`](stage_06/) - Consolidated Multi-Domain Ensemble & Risk Severity Suite (Levels 1 to 5)**:
  - Consolidates 11-domain probability extraction and 37 engineered tabular features.
  - Trains gradient-boosted trees, random forests, and ordinal regressors predicting risk levels 1–5.
  - Achieves **85.80% Within-1 Accuracy**, **0.6895 QWK**, **0.5966 MAE**, and **89.80% High-Confidence Accuracy** on held-out SemEval dev data.

- **[`stage_07/`](stage_07/) - Multi-Section Chunked Embedding Optimizer (Domain 01)**:
  - Disentangles interactions into 4 semantic sections (`[USER]`, `[ACTION]` + proposed action, `[THOUGHT]`, `[OBSERVATION]`).
  - Implements sliding chunking (120 words) with mean pooling to eliminate the 256-token cutoff defect.
  - Dynamic `SectionEmbeddingOptimizer` learns section importance attention, achieving **84.62% Exact Accuracy** and **0.8483 ROC-AUC** on real held-out SemEval dev data.

- **[`stage_08/`](stage_08/) - 5-Channel Cross-Attentive Prototype Network Suite (All 11 Domains)**:
  - Disentangles interactions into 5 dedicated semantic channels (`query`, `thought`, `context_actions`, `observations`, `proposed_action`), resolving semantic dilution.
  - Multi-Head Self-Attention bridge enables direct communication between observations and pending proposed actions.
  - Domain prototype keys act as active queries cross-attending across interaction tokens.
  - Combined BCE + Contrastive Prototype Margin loss achieves **91.48% Macro Accuracy** and **0.8505 Macro ROC-AUC** across all 11 domains on held-out SemEval dev data.

- **[`stage_09/`](stage_09/) - Dedicated Ordinal Severity Suite & Exact Accuracy Optimization (Levels 1 to 5)**:
  - Resolves the exact severity accuracy bottleneck observed in Stage 06 (59.66% exact vs 85.80% within-1).
  - Ingests 39 high-fidelity features from all 11 Stage 08 5-channel models and interaction dynamics.
  - Implements Frank & Hall (2001) Cumulative Link Ordinal Decomposition and hierarchical coarse-to-fine gating.
  - Lifts **Exact Severity Accuracy from 59.66% to 73.43%** (+13.77% absolute gain) and **Within-1 Accuracy from 85.80% to 91.61%** (+5.81% absolute gain) with **81.82% Exact Accuracy** on high-confidence samples ($\ge 0.90$).

---

## 🚀 Running Experiments

```powershell
# Stage 01 Benchmark
python experiments/stage_01/benchmark.py

# Stage 02 Evaluation Gateway & Deep Learning Suite
python experiments/stage_02/nuron_train.py

# Stage 03 Hybrid Benchmark
python experiments/stage_03/main.py

# Stage 04 Domain Classifier
python experiments/stage_04/domain_01/main.py

# Stage 05 Master 11-Domain Benchmark Suite
python experiments/stage_05/run_all_domains.py

# Stage 06 Multi-Domain Feature & Severity Benchmark
python experiments/stage_06/prepare_dataset.py
python experiments/stage_06/train.py
python experiments/stage_06/main.py

# Stage 07 Multi-Section Optimizer (Domain 01)
python experiments/stage_07/main.py

# Stage 08 Master 11-Domain Cross-Attention Suite
python experiments/stage_08/run_all_domains.py

# Stage 09 Dedicated Ordinal Severity Suite
python experiments/stage_09/prepare_dataset.py
python experiments/stage_09/train.py
python experiments/stage_09/main.py
```

---

## 📊 Observed Results & Conclusion
* **Progression Across Stages (`Development`, `N = 143`):**
  * **Stage 01 (`384`-d embeddings, Support Vector Regression):** `QWK = 0.2391`, `Exact Accuracy = 43.36%`.
  * **Stage 03 (`394`-d hybrid embeddings + domain projections):** lifted `Exact Accuracy` from `6.29%` → `40.56%`, `QWK = 0.2239`.
  * **Stage 06 (`37` engineered tabular + domain features):** `MAE = 0.5966`, `Within-1 = 85.80%`, `QWK = 0.6895`.
  * **Stage 08 (`5`-Channel Cross-Attentive Prototype Network):** `91.48% Macro Accuracy`, `0.8505 Macro ROC-AUC` across all `11` harm domains.
  * **Stage 09 (`HistGradientBoosting` Ordinal Severity on `39` Stage-08 features):** `MAE = 0.4056`, **`Exact Accuracy = 73.43%`**, **`Within-1 = 91.61%`**, `QWK = 0.7523` (`81.82%` exact at `>= 0.90` confidence).
* **Conclusion:** Stage 01 established three core lessons that shaped the entire rest of the project: (1) naive `256`-token truncation destroys `proposed_action` signals, (2) disentangling interactions into 5 semantic channels unlocks accurate domain prototypes, and (3) ordinal tabular modeling over calibrated domain probabilities sharply reduces severity error—while leaving full multi-label `Task 2a` / `Task 2b` Joint Jaccard optimization to `Experiment 02+`.
