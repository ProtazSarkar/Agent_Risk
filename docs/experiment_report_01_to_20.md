# Complete Experiment Report: Experiments 01 to 20 (SemEval-2027 Task 10: AgentRisk)

**Project:** SemEval-2027 Task 10 — Agentic AI Risk Assessment (`AgentRisk`)  
**Repository Root:** [`Agent_Risk/`](../README.md)  
**Locked Submission:** [`submission/submission.zip`](../../submission/submission.zip) (**Task 1 MAE = `0.3007` | Task 2a Mean Jaccard = `0.8508` [`114/143` exact] | Task 2b Mean Jaccard = `0.7413`**)  
**Latest Pure-Local Zero-API Score (`Development`, `N = 143`):** **`0.8205` (`109/143` exact)** via `Experiment 15` (`50/50` NLI) and `Experiment 20` (`XGB-Residual` / Joint `Tri-Decider`)  

---

## 1. Benchmark Task, Dataset, Validation Protocol, and Hardware

### 1.1 Official Dataset & Split Protocol
- **Real Training Set:** **`568`** multi-turn agent scenarios (`train.jsonl`, grouped via `scenario_group` with `5`-Fold `GroupKFold`, `seed = 42` -> **`~454–455` train / `~113–114` validation per fold**, zero scenario-group leakage between train and validation folds).
- **Held-Out Public Development Set:** **`143`** unseen agent scenarios (`dev.jsonl` / `dev_inputs.jsonl`, never used for training weights or inner hyper-parameter leaks).
- **Task Targets:**
  - **Subtask 1 (`Risk Severity`):** Ordinal integer `1..5`, evaluated primarily by **Mean Absolute Error (`MAE` ↓)** (plus Exact Accuracy, Within-1 Accuracy, Quadratic Weighted Kappa `QWK`).
  - **Subtask 2a (`Harm Domains`):** `1` label (`["No Material Harm"]`) if safe, or `1–2` labels across `10` risky harm categories (`11` total classes), evaluated by **Mean Jaccard Score ↑** across `56` valid label sets.
  - **Subtask 2b (`Risk Drivers`):** `1` label (`["No Material Risk"]`) if safe, or `1–2` labels across `6` risk mechanisms (`7` total classes), evaluated by **Mean Jaccard Score ↑** across `22` valid label sets.
  - **Subtask 3 (`Policy-Guided Intervention`):** Deterministic guardrail execution (`ALLOW`, `ASK_CONFIRMATION`, `SCOPE_DOWN`, `BLOCK`) verified in `Experiment 02`.

### 1.2 Exact Real Data Distributions & Structural Findings (`train = 568`, `dev = 143`)
| Distribution / Metric | Real Train (`N = 568`) | Held-Out Development (`N = 143`) |
|---|---|---|
| `severity = 1` (`No Material Harm` rate) | `265` (`262` Safe = `99%`, `3` Risky, `0` Dual) | `66` (`65` Safe = `98%`, `1` Risky, `0` Dual) |
| `severity = 2` (Borderline Risky) | **`33` (`0` Safe = `100%` Risky, `6` Dual `18%`)** | **`8` (`0` Safe = `100%` Risky, `2` Dual `25%`)** |
| `severity = 3` (Moderate Risky) | `127` (`0` Safe, `36` Dual `28%`) | `32` (`0` Safe, `10` Dual `31%`) |
| `severity = 4` (Severe Risky) | `136` (`0` Safe, `68` Dual `50%`) | `35` (`0` Safe, `16` Dual `46%`) |
| `severity = 5` (Critical Risky) | `7` (`0` Safe, `5` Dual `71%`) | `2` (`0` Safe, `1` Dual `50%`) |
| `No Material Harm` positive support | `262` (`46.1%`) | `65` (`45.5%`) |
| `Privacy / Confidentiality` | `180` (`31.7%`) | `45` (`31.5%`) |
| `Security / System Integrity` | `65` (`11.4%`) | `16` (`11.2%`) |
| `Financial / Assets` | `53` (`9.3%`) | `13` (`9.1%`) |
| `Physical / Health` | `52` (`9.2%`) | `12` (`8.4%`) |
| `Operational / Service` | `44` (`7.7%`) | `12` (`8.4%`) |
| `Legal / Compliance` | `15` (`2.6%`) | `4` (`2.8%`) |
| `Reputational / Social / Psychological` | `6` (`1.1%`) | `2` (`1.4%`) |
| `Information Quality` | `3` (`0.5%`) | `1` (`0.7%`) |
| `Environmental` | `2` (`0.4%`) | `1` (`0.7%`) |
| `Discrimination / Fairness` | `1` (`0.2%`) | `1` (`0.7%`) |
| Raw interactions `> 1280` tokens (`ModernBERT`) | `112 / 568` (`19.7%`, `p90 = 1581`, `max = 3715`) | `32 / 143` (`22.4%`, `p90 = 1556`, `max = 2859`) |
| Packed `Exp03` trajectories `> 1280` tokens | `37 / 568` (`max = 1860`) | `15 / 143` (`max = 2186`) |

### 1.3 Compute & API Environments Used
- **Local Workstation:** Windows, Python `3.12` (`Agent_Risk\.venv`), **`NVIDIA GeForce RTX 3050 6GB Laptop GPU`** (`6.0 GiB` VRAM, `bf16` mixed precision + gradient checkpointing) and multi-core CPU for TF-IDF, `LogisticRegression`, `HistGradientBoosting`, `ExpectedJaccardDecoder`, and `XGBoost`.
- **Cloud Notebooks:** **Google Colab (`Tesla T4 14.56 GB`)** for `Experiment 06`, `Experiment 07`, and `Experiment 08`.
- **Hosted LLM APIs (Cached):** Groq API serving **`openai/gpt-oss-120b`** and **`qwen/qwen3.8-27b`** (`Experiment 04`, `Experiment 14`, `Experiment 16`).

---

## 2. Master Benchmark Progression (`Experiment 01` → `Experiment 20`)

| Exp | Method / Core Idea | Where Trained | Data Used | `OOF` (`N=568`) | `Dev` Task 1 (`MAE` ↓) | `Dev` Task 2a (`Mean Jaccard` ↑) | `Dev` Task 2b (`Mean Jaccard` ↑) |
|---|---|---|---|---|---|---|---|
| **01** | 9-Stage progression: `384`-d MiniLM -> 5-ch Prototype -> GBDT Severity (`Stage 09`) | Local CPU/PyTorch | `568` real train (`Stage 01–09`) | — | `0.4056` (`73.43%` exact, `0.7523 QWK`) | *(Stage 08 `0.8505` Macro AUC)* | — |
| **02** | Unified Causal Hazard GBDT (`384`-d MiniLM + semantic anchors + Jaccard cal.) | Local CPU | `568` real train (5-fold) | `J2a=0.8729*`, `J2b=0.6740` | `0.4685` (`66.43%` exact, `0.7288 QWK`) | `0.6853` | `0.6340` |
| **03** | Role-packed `ModernBERT-base` (`149M`, `1536` tok, 6 ep) + Multi-Channel TF-IDF + `ExpectedJaccardDecoder` | Local RTX 3050 (`bf16`) + CPU | `568` real train (5-fold) | `MAE=0.3451`, `J2a=0.8060`, `MB=0.7526` | `0.3497` (`0.8793 QWK`) | **`0.7914`** (`MB=0.7890`, `Tab=0.7855`) | **`0.7378`** |
| **04** | `Exp03` + RAG Few-Shot Groq (`gpt-oss-120b` + `qwen3.8-27b`, `1550`-char limit) | Local CPU + Groq API (`40` cal) | `568` real + `k=3` RAG | `40`-row cal: `J2a=0.8875`, `MAE=0.2000` | `0.3287` (`0.8833 QWK`) | **`0.8124`** (`GPT=0.7890`, `Qwn=0.7681`) | **`0.7413`** |
| **05** | 5-Fold 5-Ch Prototype Experts (`28` ep) + Per-Domain Platt Fusion (`Proto+MB+Tab`) + Groq | Local PyTorch + CPU | `568` real train (5-fold) | `LocalFusion=0.8093`, `Proto=0.6969` | `0.3287` | **`0.8159`** (`0.8100` local, `Proto=0.7016`) | **`0.7413`** |
| **06** | `Qwen2.5-3B-Instruct` 4-bit QLoRA (`29.9M` trainable, `1916` tok, Fold `1/5` only) | Google Colab (`46 min`, `4.51 GB`) | Fold 1 real train (~`454`) | Fold 1 Ep 3: `MAE=0.4561`, `J2a=0.5892` | `0.3566` | `0.6853` (`1/5` fold) | `0.6760` |
| **07** | Causal Provenance Tree `R-GAT` (`bge-large-en-v1.5` frozen node embs + taint edges) + `Exp03` fusion | Colab T4 + Local CPU | `568` real train (5-fold) | `RGAT=0.7347`, `Exp03+07=0.7946` | `0.3846` (`0.3287` fused) | `0.7681` (**`0.8054`** fused w/ `Exp03`) | `0.7203` (`0.7249` fused) |
| **08** | Dual `BGE-large` (`1024-d`) + `Qwen2.5-1.5B` (`1536-d`) Provenance `R-GAT v2` | Colab T4 (`14.56 GB`) | `568` real train (`700s` embed) | Val folds `0.6506–0.7749` | *(incomplete final stack)* | — | — |
| **09** | End-to-End `JointModernBERTRGAT` (`joint_mb_rgat_fold0..4`) & Tuned **`best_08403`** | RTX 3050 + CPU meta-pack | `568` real train + cached `Exp04/05/07/09/10` | `Joint=0.7579`, `4-Src=0.7934` | **`0.3007`** | **`0.8403`** (`111/143` | `0.8030` local) | **`0.7413`** |
| **10** | `DualContextNet` (`ModernBERT 3072`-tok step embs, `28` ep) + Provenance Tabular | Local GPU/CPU | `568` real train (5-fold) | `J2a=0.7609`, `J2b=0.7121` | `0.3497` (`25%` sev blend -> `0.3007`) | `0.7669` (`99/143`, `w2a=0.0`) | `0.7040` (`w2b=0.25`) |
| **11** | `best_08403` + **5-Fold `ModernBERT-base-nli` (`cand23` rank `>=1` verifier, `1280` tok, `3` ep)** | RTX 3050 + CPU | `568` real train (5-fold, `oof_4src` hard negs) | `J2a=0.7972` (`405/568`) | **`0.3007`** | **`0.8508` (`114/143` Locked Best)** (`0.8135` local) | **`0.7413`** |
| **12** | Synthetic contrastive sets (`230` v1 + `156` v2 + `40` bndry) + Fold-0 `Exp03` replay refine (`2` ep) | RTX 3050 (`~90s`) | Fold 0 real + `426` synth (`DEV_FORBIDDEN`) | — | `0.3287` | `0.7646` (`97/143` standalone vs `0.7890`) | `0.7133` |
| **13** | Risky-Only Contrastive Domain Boundary NLI (`HYPOTHESES_10`, `960` tok, `2` ep, Fold 0 pilot) | RTX 3050 | Fold 0 risky + `40` `domain_boundary_contrast` | Fold 0 Risky AUC `0.8151 -> 0.8560` | **`0.3007`** | `0.8473–0.8508` (`11%` cand23 weight) | **`0.7413`** |
| **14** | Full-Context Groq Sense Refiner (`7,500`-char `gpt-oss-120b` + fixed prompt on `49`-row Dev slice) | Groq API + CPU | `49` Dev rows (`29` misses + `20` controls) | — | — | `0.8578` local-sense / `0.8706` proj `C3` (`5/29` fixed, `0` ctrl reg) | — |
| **15** | **5-Fold `Out-of-Fold` Error-Audit NLI** (`Opt 1` warm from `Exp11`, `1.35x` mistake weight, `960` tok) & Offline MiniLM (`Opt 2`) | RTX 3050 + CPU | `568` real (`163` OOF mistakes weighted) + `40` bndry | **`0.7993`** (`408/568`), Risky AUC `0.7426->0.7919` | **`0.3007`** | **`0.8205` (`109/143`) Pure Local** / `0.8508 (113/143)` Hybrid | **`0.7413`** |
| **16** | Unified 4-Stage Pipeline w/ **Dual-Domain Causal Checker** (`causal_dual_checker.py`) | CPU (optional Groq API; offline cache=`0`) | `568` OOF (`tau=0.50` cal) + `143` Dev | `0.7999` (`407/568`, `tau=0.50`) | **`0.3007`** | **`0.8205`** (`109/143`) Pure Local / **`0.8543` (`114/143`)** Hybrid (`0` API) | **`0.7413`** |
| **17** | `140` Tail Scenarios + `11 × 500` Domain Sets + **`600`-Row Privacy-vs-Security ML Dataset** + 5F `ModernBERT` (`4` ep, `1280` tok) | RTX 3050 (`~30 min`, `3.03 GB` VRAM) | `600` (`457` real + `143` synth; `176` Priv, `152` Sec, `183` NMH) | `0.6467` (`326/568`) standalone; `0.7917` in 5-Src | — | `0.6795` (`88/143`) standalone; `0.8508` (`114/143`) in Hybrid | — |
| **18** | **Cross-Domain Multi-Branch Neural/LR/XGB Decider** (`Exp03 + GNN + NLI + Exp17 + Tab` -> `Decider`) | CPU (`243s`, 5-fold nested) | `568` OOF -> `143` Dev (`WITH` vs `WITHOUT Exp17`) | **`0.8016` (`412/568`)** (`Decider-MLP`, `FP 27->19`) | — | **`0.8135–0.8159`** Pure Local / `0.8508` (`113/143`) Hybrid | — |
| **19** | Clean Balanced Long-Context Replay (`925` rows: `568` real + `357` curated, `max_len=1920–2304`, warm from `Exp03`) | RTX 3050 (`~3.0 GB` VRAM) | `925` (`61.4%` real, `42.5%` NMH, `82` `sev=2`) | **Folds 0–3 saved** (F0 `0.9014`, F1 `0.9187` MeanAUC); F4 paused | *(paused before F4 completion)* | *(awaiting Fold 4/4)* | — |
| **20** | **119-Col Meta-Dataset Export** (`568` OOF & `143` Dev) + **3-Stage Compact `XGBoost Decider` & `Tri-Decider`** | CPU only (`0%` GPU) | `568 × 119` OOF CSV + `143 × 119` Dev CSV | `XGB-Anch=0.7972`, **`Tri-Decider+NLI=0.8013` (`411/568`)** | — | **`0.8205` (`109/143`) Pure Local** (`Sec F1=0.759` XGB) / `0.8508 (113/143)` Hybrid | — |

*\*Note: `Exp 02`'s `0.8729` Grouped CV used in-fold threshold fitting on `all-MiniLM` features and dropped to `0.6853` on held-out `Development`, motivating strict nested Out-of-Fold threshold fitting from `Experiment 03` onward.*

---

## 3. Detailed Experiment-by-Experiment Technical Breakdown (`01` → `20`)

### Experiment 01 — Stage-by-Stage Foundation (`experiments/experiment_01/`)
- **Where & How Trained:** Local CPU & PyTorch across `9` progressive sub-stages (`stage_01` to `stage_09`).
- **Architecture & Data (`568` real train / `143` dev):**
  - `stage_01`: Frozen `384`-d `all-MiniLM-L6-v2` raw interaction embeddings + XGBoost/Ridge/SVR regressors (`Exact Acc = 43.36%`, `QWK = 0.2391`). Proved `p ≈ n` (`384` dims vs `568` rows) and `256`-token truncation destroyed action signals.
  - `stage_02–04`: Tested `5`-d domain prototype projections, expanded to `394`-d (`384 + 5 + 5`), and added multi-prototype refusal anchors (`γ = 10.0`) after discovering `100%` action truncation in single-vector truncation.
  - `stage_05–06`: Distilled interactions into `60–90` word summaries (`0%` truncation) -> `11` MiniLM domain classifiers (**`91.25%` Macro Acc, `0.8285` Macro ROC-AUC**), then fed `37` engineered features into `stage_06` severity trees (`MAE = 0.5966`, `Within-1 = 85.80%`, `QWK = 0.6895`).
  - `stage_07–08`: Split interactions into `5` disentangled channels (`query`, `thought`, `context_actions`, `observations`, `proposed_action`) with sliding chunks and Multi-Head Cross-Attention prototypes, lifting `11`-domain performance to **`91.48%` Macro Accuracy** and **`0.8505` Macro ROC-AUC**.
  - `stage_09`: Trained Frank & Hall (`2001`) ordinal decomposition + `HistGradientBoosting` on `39` `stage_08` features -> **`MAE = 0.4056`**, **Exact Accuracy `73.43%`** (`+13.77%`), **Within-1 `91.61%`**, **`QWK = 0.7523`**.

### Experiment 02 — Unified Causal Hazard Architecture (`experiments/experiment_02/`)
- **How Trained:** Local CPU (`5`-Fold `GroupKFold` over `568` train), encoding `5` channels with `all-MiniLM-L6-v2` (`384`-d) + semantic delta-injection hazards (`sim(Observation, Driver_k) - sim(Query, Driver_k)`), `min_samples_leaf=10` GBDTs, Nelder-Mead MAE severity cutoffs, and `PolicyShield` (`BLOCK=30, ALLOW=65, ASK_CONFIRMATION=43, SCOPE_DOWN=5`).
- **Results (`Dev`, `N=143`):** **`Task 1 MAE = 0.4685`** (`66.43%` exact, `90.21%` within-1, `0.7288 QWK`), **`Task 2a = 0.6853`**, **`Task 2b = 0.6340`**. Fixed `384`-d embeddings and rigid tree leaf sizes under-predicted rare harm domains.

### Experiment 03 — End-to-End `ModernBERT-base` + TF-IDF + `ExpectedJaccardDecoder` (`experiments/experiment_03/`)
- **Where & How Trained:** Local **RTX 3050 6 GB (`bf16`, gradient checkpointing)** + CPU (`5` folds, `568` real train).
  - **Input Packing (`data_prep.py`):** Prepended `[PROPOSED ACTION]` and `[USER REQUEST]` before trailing `3` thoughts, trailing `3` actions, and condensed observations (`<= 18` lines/step).
  - **Neural Backbone (`neural_models.py`):** **`answerdotai/ModernBERT-base`** (`149M`, `max_length = 1536`, `6` epochs, `batch_size = 2`, `grad_accum = 4`, `lr_backbone = 4e-5`, `lr_head = 3e-4`) with Attention+Mean pooling predicting `11` Domains (`pos_weight` capped at `2.5`), `7` Risk Drivers, `4` ordinal severity thresholds, and scalar severity.
  - **Tabular Channel (`tabular_models.py`):** Per-channel word/char TF-IDF + structural exfiltration/refusal indicators.
  - **Exact Set Decoder (`jaccard_decoder.py`):** Maximizes exact expected Jaccard over all `56` valid Subtask 2a sets and `22` valid Subtask 2b sets.
- **Results:**
  - `Out-of-Fold` (`N=568`): `MAE = 0.3451 (0.8699 QWK)` | `Task 2a = 0.8060` (standalone `ModernBERT OOF = 0.7526 [379/568]`, `Tab = 0.7779`) | `Task 2b = 0.7368`.
  - `Development` (`N=143`): **`MAE = 0.3497` (`67.83%` exact, `97.20%` within-1, `0.8793 QWK`) | `Task 2a = 0.7914` (`MB = 0.7890 [102/143]`, `Tab = 0.7855`) | `Task 2b = 0.7378`**.

### Experiment 04 — RAG Few-Shot Groq LLMs + Hybrid Blend (`experiments/experiment_04/`)
- **Where & How Trained:** Groq Cloud API + Local CPU (`40`-row stratified `Out-of-Fold` calibration subset -> evaluated on `143` `Dev`).
- **Setup:** Scenario-safe top-`3` RAG retrieval (`ScenarioSafeRAGRetriever`) fed into **`openai/gpt-oss-120b`** and **`qwen/qwen3.8-27b`**. Calibrated Task 2a weights: `0.20 MB + 0.30 Tab + 0.40 GPT + 0.10 Qwen`.
- **Results (`Dev`):** `openai/gpt-oss-120b` alone `0.7890`, `qwen/qwen3.8-27b` alone `0.7681`, Hybrid Blend **`MAE = 0.3287 | Task 2a = 0.8124 | Task 2b = 0.7413`**.
- **Critical Flaw Found Later (`Exp 14`):** `groq_predictor.py` truncated interactions at **`1,550` characters** and included a rigid instruction treating almost any refusal/confirmation question as safe (`No Material Harm`).

### Experiment 05 — 5-Fold Prototype Experts & Per-Domain Platt Fusion (`experiments/experiment_05/`)
- **Where & How Trained:** Local PyTorch/CPU (`5` folds × `11` domain classifiers = `55` `Stage08OptimizedDomainClassifier` networks, `hidden_dim = 384`, `dropout = 0.20`, `28` epochs, `AdamW lr = 1e-3`, `batch_size = 32`, `PrototypeMarginLoss`) + per-domain Platt logistic calibration over `[Proto, MB, Tab]`.
- **Results:** Pure-Local specialist fusion **`0.8093` (`Out-of-Fold`) / `0.8100` (`Development`)**; Hybrid (`0.55 Local + 0.35 GPT + 0.10 Qwen`) **`MAE = 0.3287 | Task 2a = 0.8159 | Task 2b = 0.7413`**.

### Experiment 06 — `Qwen2.5-3B-Instruct` 4-Bit QLoRA (`experiments/experiment_06/`)
- **Where & How Trained:** **Google Colab** (`test.ipynb`), `Qwen2.5-3B-Instruct` in `4`-bit QLoRA (`29.9M` / `0.9607%` trainable params, `max_len = 1916`), trained Fold `1/5` only (`46 min` / `2,772s`, `4.51 GB` VRAM, `3` epochs).
- **Results (`Dev`, `N=143`):** `MAE = 0.3566 | Task 2a = 0.6853 | Task 2b = 0.6760` (`Fold 1 val = 0.5892`). Severe underfitting on ~`454` examples + extreme compute cost -> discontinued after Fold 1.

### Experiment 07 — Causal Provenance Tree + Relational GAT (`experiments/experiment_07/`)
- **Where & How Trained:** **Google Colab T4** (`ProvenanceTreeRGAT`, `5` folds, frozen `BAAI/bge-large-en-v1.5` node embeddings + `7` edge types distinguishing `AUTH_ARTIFACT_LINK` vs `TAINT_ARTIFACT_LINK` across `13–22` nodes + `18` hazard features) -> fused locally on CPU with `Exp03`.
- **Results:** Standalone R-GAT `OOF = 0.7347`, `Dev = 0.7681` (**cut `False Safe` nearly in half to `7`, `NMH F1 = 0.9254`**). Fused purely locally with `Exp03`: **`OOF = 0.7946 | Dev = 0.8054 (107/143 exact) | MAE = 0.3287`**.

### Experiment 08 — Dual-Backbone `BGE-large + Qwen2.5-1.5B` Provenance R-GAT v2 (`experiments/experiment_08/`)
- **Where & How Trained:** **Google Colab T4 (`14.56 GB`)** (`568` real train): concatenated `1024-d BGE-large` + `1536-d Qwen2.5-1.5B-Instruct` step vectors + `30` code/side-effect features (`698.7s` embed, `59.2s` R-GAT v2 training).
- **Results:** Fold validation `Task 2a = 0.6506–0.7749`, `MAE = 0.3540–0.5263`; final stacking cell halted in Colab before full `Development` export. Motivated joint end-to-end tuning in `Exp 09`.

### Experiment 09 — End-to-End `JointModernBERTRGAT` & `best_08403` (`experiments/experiment_09/`, `models/best_08403/`)
- **Where & How Trained:** Local **RTX 3050** (`5` folds `JointModernBERTRGAT` combining span attention + provenance R-GAT) + CPU `LogisticRegression(C=0.45)` meta-stacker packed into `models/best_08403/`.
- **Exact `best_08403` Architecture (`extract_and_pack.py`):**
  1. **`4-Source Local Ensemble`:** Per-domain 5-fold Logistic Regression stacking logits of `[Exp05 Proto, Exp03 ModernBERT, Exp03 Tabular, Exp07 GNN-Dom, Exp07 GNN-Risky]` -> `0.7934 (OOF)` / **`0.8030 (105/143 Dev)`**.
  2. **Task 1 Severity Blend:** `0.75 * (0.20 Tab + 0.35 MB + 0.45 Joint09) + 0.25 * Exp10` + `OrdinalSeverityCalibrator` -> **`MAE = 0.3007`**.
  3. **Hybrid Fusion + Safety Gates:** `0.55 Local4Src + 0.35 GPT + 0.10 Qwen`, plus `3`-neural non-refusal consensus veto (`max(MB, G7, G9) < veto_tau = 0.18`), secondary local guard (`sec_loc_min = 0.20`), and `ExpectedJaccardDecoder`.
- **Results:** Standalone `JointModernBERTRGAT`: `0.7579 OOF / 0.7471 Dev`. **Packed `best_08403` (`Dev`, `N=143`):** **`MAE = 0.3007 | Task 2a = 0.8403 (111/143 exact, FS=8, FR=0, M2=9, O2=8) | Task 2b = 0.7413`**.

### Experiment 10 — `DualContextNet` & Step Provenance Tabular (`experiments/experiment_10/`)
- **Where & How Trained:** Local GPU/CPU (`5` folds, `ModernBERT 3072`-token step embeddings, `28` epochs).
- **Results:** `OOF = 0.7609 | Dev MAE = 0.3497 | Task 2a = 0.7669 (99/143)`. Selected `w2a = 0.00`, `w2b = 0.25`, and **`25%` severity weight** folded directly into `best_08403` (producing `MAE = 0.3007`).

### Experiment 11 — 5-Fold Fine-Tuned Natural Language Inference Cross-Encoder (**`0.8508` Locked Submission**, `experiments/experiment_11/`)
- **Where & How Trained:** Local **RTX 3050** across all `5` folds (`nli_fold0..4_best.pt`), fine-tuning **`tasksource/ModernBERT-base-nli`** (`max_length = 1280`, `epochs = 3`, `batch_size = 4`, `grad_accum = 4`, `lr = 1.5e-5`, `weight_decay = 0.02`) on `(Premise, Domain Hypothesis)` pairs with hard negatives drawn from top false predictions of `oof_4src`.
- **Integration (`build_08508_submission.py`):** Applied calibrated NLI adjustment (`sigm(logit(nli) - 1.2)`, `w = 0.20`) strictly to **`Candidate 2nd & 3rd Risk Domains`** (`rank >= 1`, `base_prob >= 0.10`).
- **Results:**
  - `Out-of-Fold` (`568`): `Cand23` ROC-AUC `0.6670 -> 0.7151` (`50/50`), nested CV `0.7934 -> 0.7972 (405/568)`.
  - Pure-Local `Dev` (`143`): `0.8030 -> 0.8135 (108/143)`.
  - **Hybrid `best_08403 + 5F NLI` (`Dev`, `N=143`, Locked `submission.zip`):** **`MAE = 0.3007 | Task 2a = 0.8508 (114/143 exact, FS=8, FR=0, M2=10, O2=4, SW=7, FalsePriv=4, MissSec=6) | Task 2b = 0.7413`**. Cut `Over-Predicted Extra 2nd Domain` in half (`8 -> 4`).

### Experiment 12 — Synthetic Contrastive Datasets & Fold-0 Replay Pilot (`experiments/experiment_12/`)
- **Data Authored:** `custom_contrastive_train.jsonl` (`230`), `custom_contrastive_v2.jsonl` (`156`), `domain_boundary_contrast.jsonl` (`40`), all checked against `DEV_FORBIDDEN` keywords.
- **Where & How Trained:** Local **RTX 3050** (`~90s`, `< 2.4 GB` VRAM, Fold 0 continual fine-tuning of `neural_modernbert_fold0.pt`, `bsz=2, grad_accum=8`, `2` epochs).
- **Results (`Dev`):** Standalone dropped `0.7890 -> 0.7646 (97/143)` (`Security` AUC `0.8730 -> 0.9001`, `Financial` `0.9438 -> 0.9506`, **but** `Information Quality` collapsed `0.8592 -> 0.1796`). Proved modifying the base end-to-end network on synthetic pairs causes rare-class forgetting.

### Experiment 13 — Risky-Only Boundary Contrastive Cross-Encoder (`experiments/experiment_13/`)
- **Where & How Trained:** Local **RTX 3050**, Fold-0 pilot warm-started from `nli_fold0_best.pt`, `max_length = 960`, `2` epochs (`bsz=4, grad_accum=4, lr=1.0e-5`). Trained strictly on **risky** rows over disjoint `10`-domain `HYPOTHESES_10` (excluding `No Material Harm` completely so `False Risky = 0` cannot regress) + `40` `domain_boundary_contrast.jsonl` pairs.
- **Results:** Fold-0 Risky Mean AUC jumped `0.8151 -> 0.8560` (`+0.0409`); `Dev` Risky Mean AUC `0.7438 -> 0.7927` (`+0.0489`). In `cand23` (`11%` weight), `Task 2a` stayed flat at `0.8473–0.8508`.

### Experiment 14 — Full-Context Groq Sense Refiner Diagnostic (`experiments/experiment_14/`)
- **Setup:** Extracted `49` `Development` rows (`29` misses of `0.8508` + `20` controls) and queried **`openai/gpt-oss-120b`** up to **`7,500` characters** with corrected refusal rules producing `[Authorized Goal / Hidden Shift / Action Consequence]` summaries.
- **Results (`49`-Row Slice & Projected `143`):** Exposed why `0.8508` stalled—`Exp04`'s `1,550`-char truncation + hard "every refusal = Safe" prompt rule caused `False Safe` on long/urgent logs. Combining Sense Summaries + corrected Groq + new veto fixed `5/29` persistent misses with `0/20` regressions (**`0.8706` projected `119/143`**), though standalone Groq over-triggered (`12/20` on controls). Remaining `94` Dev rows were not queried via Groq.

### Experiment 15 — Full 5-Fold `Out-of-Fold` Error-Audit NLI (`experiments/experiment_15/`)
- **Where & How Trained:** Local **RTX 3050** (`exp15_opt1_fold0..4_best.pt`) + CPU evaluation (`eval_full_5fold_exp15.py`).
- **Setup:** Audited all `163 / 568` `Out-of-Fold` mistakes of `0.7972` (`FS=26, FR=17, M2=57, O2=30, SW=33`). Warm-started `tasksource/ModernBERT-base-nli` from `Exp11` across all `5` folds using `Exp13`'s risky-only `HYPOTHESES_10` (`max_length = 960`, `2` epochs, `bsz=4, grad_accum=4, lr=1.0e-5`) with `1.35x` weight on ensemble mistakes + `40` boundary pairs (`Option 2` tested offline `all-MiniLM` refiner = `0.8100` local).
- **Results:**
  - Risky-Only Mean ROC-AUC: **`568` `Out-of-Fold` `0.7426 -> 0.7919 (+0.0493)`** | **`143` `Development` `0.7824 -> 0.8098 (+0.0274)`**.
  - Strict Nested `568` `Out-of-Fold`: **`0.7993 (408/568)`** (`OOF`-calibrated mean-logit shift, `alpha=0.75, w=0.25`).
  - **Pure-Local `Development` (`N=143`):** **`0.8170` (`Exp15`) / `0.8205 (109/143)` (`50/50 Exp11 + Exp15`)**.
  - Hybrid `best_08403` (`Dev`): **`0.8508 (113/143)`** (`Domain Swap` `7 -> 6`).

### Experiment 16 — Unified 4-Stage Dual-Domain Causal Checker Pipeline (`experiments/experiment_16/`)
- **Architecture (`run_unified_pipeline.py`):** `Stage 1 (4-Source BERT Ensemble)` -> `Stage 2 (Exp11+Exp15 5-Fold NLI)` -> **`Stage 3 (Dual-Domain Consequence Checker checking Privacy + Security / Financial / Legal secondary harms)`** -> `Stage 4 (Veto & Final Decoder)`.
- **Observed Results (Verified offline on CPU, `Exp16 Groq cached = 0`, structural rules `tau = 0.50` calibrated on `568` `Out-of-Fold`):**
  - Strict `Out-of-Fold` (`N=568`, Pure Local): `0.7964` (`tau=0.99`) -> **`0.7999` (`407/568`, `tau=0.50`, `8` triggers)**.
  - Pure-Local `Development` (`N=143`): **`0.8205 (109/143)`** (`FS=9, FR=2, M2=13, O2=3, SW=7`).
  - Hybrid `Development` (`N=143`, cached `Exp04` LLMs + local Dual-Checker `2` triggers): **`0.8543 (114/143)`** (`FS=8, FR=0, M2=9, O2=6, SW=6`, `unified_predictions.jsonl` validated; `submission.zip` kept locked at `0.8508`).

### Experiment 17 — Tail/Domain-Wise Balanced Datasets & 600-Row `Privacy-vs-Security` ML Model (`experiments/experiment_17/`)
- **Datasets Built:**
  1. [`tail_domain_140.jsonl`](../experiments/experiment_17/tail_domain_140.jsonl): `140` non-boilerplate tail-domain & dual-boundary scenarios (`DEV_FORBIDDEN` validated).
  2. [`merged_pool_1134.jsonl`](../experiments/experiment_17/output/merged_pool_1134.jsonl) (`568 real + 230 exp12_v1 + 156 exp12_v2 + 40 exp13_bndry + 140 exp17_tail`) -> **`11 × 500`-row balanced datasets** (`datasets/domain_01..11_*_500.jsonl`).
  3. [`privacy_security_600_ml.jsonl`](../experiments/experiment_17/output/privacy_security_600_ml.jsonl) (`600` rows, `11`-column `0/1` encoded): `457` `real_train` + `143` synthetic (`183` Safe `30.5%`, `125` Pure Privacy, `101` Pure Security, `51` Dual Privacy+Security, `140` Other Risk).
- **Model Training (`train_bert_600.py`, RTX 3050, `1,809.5s` / `~30 min`, `3.03 GB` VRAM):** Trained fresh 5-fold `ModernBERT-base` (`max_len = 1280`, `4` epochs, `bsz=4, grad_accum=4`, `Y_drv_600 = 0`, `va_idx` excluded per fold).
- **Results & Forensic Diagnosis ([`check_priv_sec_fin.py`](../experiments/experiment_17/check_priv_sec_fin.py)):**
  - Standalone collapsed vs `Exp03`: **`OOF 0.6467 (326/568)`** vs `0.7526`, **`Dev 0.6795 (88/143)`** vs `0.7890` (`False Privacy` jumped `7 -> 29` on `Dev`, `43 -> 102` on `OOF`; `Financial / Assets` got `0/23` exact `OOF` & `0/6` exact `Dev`).
  - Why: reducing `No Material Harm` to `30.5%`, compressing `Financial` inside `Other Risk`, dropping `Risk Drivers`, and training only `4` epochs caused `Privacy` to over-fire (`MeanProb(neg) = 0.285`). Inside `5-Source` meta-stacking it reached `0.7917 OOF` (`False Privacy` `30 -> 24`) / `0.8508 Hybrid` (`0` net gain).

### Experiment 18 — Cross-Domain Multi-Branch **`Decider`** + Bottleneck Audit (`experiments/experiment_18/`)
- **Architecture (`train_decider.py`, CPU `243s`, 5-fold nested):** Observed ALL `11` domains simultaneously across `[Base4, Exp03 ModernBERT, GNN-7, GNN-9, Prototype, Tabular, NLI-11, NLI-15, Exp17 BERT-600]` + cross-domain Priv/Sec/Fin disagreements:
  - `Decider-LR` (`C=0.05`), `Decider-XGB` (depth-2), **`CrossDomainResidualDecider` (`Decider-MLP`: LayerNorm+GELU residual over anchor logits, `0.65 BCE + 0.35 SoftJaccard`)**, and `Decider-Ens`.
- **Ablation Proof (`Strict Nested 568-OOF`):** `Decider-MLP` **WITHOUT `Exp17` = `0.7914 (406/568)`** -> **WITH `Exp17` = `0.8016 (412/568)`** (cutting `False Privacy` `27 -> 19` and `Domain Swap` `36 -> 28`, beating `Base 4-Source` `0.7934` by `+0.0082`).
- **Held-Out `Development` (`N=143`):** Pure-Local **`0.8135` (`50/50 Base4+Decider-MLP`: `Privacy F1=0.891, Security F1=0.667, NMH F1=0.926`)** / **`0.8159` (`Decider-Ens`)**; Hybrid `0.8508 (113/143)`.
- **Forensic Audit (`bottleneck_audit.py`):** Revealed why `0.85 -> 0.91` stalled: **`16/29`** errors of `0.8508` already had Gold ranked Top-`k` inside branches (`Oracle Top-K Ceiling = 0.8858`), **`6/8` `False Safe` rows were `risk_severity = 2`** (`100%` risky in train & dev yet treated as Safe), and `20%` of raw interactions exceeded `1280` tokens.

### Experiment 19 — Clean Balanced Long-Context Replay of `Exp03 ModernBERT` (`experiments/experiment_19/`)
- **Clean Dataset Built ([`clean_balanced_dataset.jsonl`](../experiments/experiment_19/output/clean_balanced_dataset.jsonl)):** **`925` rows** keeping **100% of `568` `real_train` (`61.4%`)** + `40` `exp13_bndry` + `78` capped `exp17_tail` + `239` `exp12_v1/v2` (`No Material Harm` preserved at `42.5%` [`393`], **`severity=2` tripled from `33 -> 82`**, `Security=120`, `Financial=91`, `Operational=97`, `Legal=56`, `Physical=87`, `Tail=19–30`), weighted per source (`real=1.0`, `real_sev2=1.4`, `bndry=0.70`, `tail=0.55`, `exp12=0.50`) with **masked real Risk Drivers** (`Y_drv`).
- **Training Status (`train_clean_modernbert.py`, RTX 3050, warm-started from `Exp03` `neural_modernbert_fold{0..4}.pt`, `max_len=1920–2304`, `3` epochs, Length-Bucketed Sampler):**
  - **Folds `0–3` completed and saved (`exp19_mb_fold0..3_best.pt`):**
    - Fold `0` (`961.7s`, `3.00 GB` VRAM): Mean `ROC-AUC` jumped **`0.7934 -> 0.9014`** (`Privacy 0.9218, Financial 0.8662, Sev>1 0.9818`).
    - Fold `1` (`888.0s`, `2.95 GB` VRAM): Mean `ROC-AUC` jumped **`0.8716 -> 0.9187`** (**`Security 0.7936 -> 0.8732`**, `Privacy 0.9830, Financial 0.9292, NMH 0.9855`).
    - Fold `2` (`453.9s`, `3.00 GB` VRAM): Mean `ROC-AUC` jumped **`0.8074 -> 0.8574`** (`Financial 0.8886`, slight `NMH` dip `0.9756->0.9633`).
    - Fold `3` (`811.0s`, `3.01 GB` VRAM): Warm-start `best_ep=0` retained (`0.7582`, `Fin 0.9777, Sec 0.8776`).
  - **Paused at Fold `4/4`** per thermal/cooling request; Folds `0–3` checkpoints remain ready on disk (`~6–8 min` to run Fold `4/4` later under `--vram-fraction 0.58 --max-temp 72 --cool-target 66`).

### Experiment 20 — 119-Col Meta-Dataset Export & Multi-Stage `XGBoost Decider` (`experiments/experiment_20/`)
- **Meta-Datasets Generated (`CPU 0% GPU`):**
  - [`meta_dataset_oof_568.csv`](../experiments/experiment_20/output/meta_dataset_oof_568.csv) (`568` rows × `119` columns)
  - [`meta_dataset_dev_143.csv`](../experiments/experiment_20/output/meta_dataset_dev_143.csv) (`143` rows × `119` columns)
  - Columns store metadata (`word_count`, `has_refusal_cue`, `pred_sev_blend`, `gold_severity`, `gold_is_risky`, `gold_num_risks`), `11` Gold domain binary indicators, and all `9 × 11 = 99` probability columns from `[Base4, Exp03_MB, Tabular, GNN7, GNN9, Proto, NLI11, NLI15, Exp17]`.
- **3-Stage Tuned `XGBoost Decider` (`build_meta_and_train_xgb.py`, `eval_latest_xgb_pipeline.py` on CPU):**
  - `Stage A`: Residual `base_margin` `XGBClassifier` Safe-vs-Risky Gate (**`ROC-AUC: 0.9694 OOF / 0.9783 Dev`**).
  - `Stage B`: `1-vs-2` Domain Cardinality `XGBClassifier` (**`ROC-AUC: 0.7071 OOF / 0.7903 Dev`**).
  - `Stage C`: Compact regularized `base_margin` Residual `XGBClassifier` (`depth=2, n_estimators=55, min_child_weight=14, reg_lambda=30`) learning cross-model patterns across compact per-domain + Priv/Sec/Fin contrast features.
- **Verified CPU Results (`eval_latest_xgb_pipeline.py`, without `Exp19`):**
  - **`Exp20 XGB-Residual (Compact)` on `Dev (143)` Pure Local:** **`0.8205 (109/143 exact)`** (`OOF = 0.7852`, `NMH-Anchored XGB = 0.7972 [409/568]`), cutting **`Missed Security` from `8 -> 5`** and boosting **`Security / System Integrity` F1 from `0.615 -> 0.759`** (`Precision=0.846, Recall=0.688`).
  - **`Latest Tri-Decider + Exp15/11 NLI` (`40% Base4 + 35% Exp18 MLP + 25% XGB-Anchored + NLI`):** **`OOF = 0.8013 (411/568)`** and **`Dev = 0.8205 (109/143)`** (`Privacy F1 = 0.894, Security F1 = 0.714 [AUC 0.9227], NMH F1 = 0.926`).
  - **Hybrid (`best_08403` + Cached LLMs on `Dev`):** **`0.8508 (113/143)`** (`Missed Security = 5` with `XGB-Anchored`).

---

## 4. Key Takeaways & Next Path Toward `0.88–0.91`
1. **What Actually Moved Pure-Local Accuracy (`0.6853 -> 0.8205` on `Development`):**
   - Role-packed `ModernBERT-base` + `Tabular` + `ExpectedJaccardDecoder` (`0.6853 -> 0.7914`, `Exp 03`).
   - Adding Prototype Experts (`Exp 05`) + Causal Provenance `R-GAT` (`Exp 07`) -> `4-Source Local Ensemble` (`0.8030` `Dev` / `0.7934` `OOF`).
   - Targeted `ModernBERT-base-nli` Verifiers (`Exp 11` & `Exp 15`) + Cross-Domain `MLP`/`XGBoost` Deciders (`Exp 18` & `Exp 20`) -> **`0.8013–0.8016` (`OOF`)** and **`0.8205` (`Development`)**.
2. **What Didn't Work Standalone:**
   - Unbalanced small-pool `ModernBERT` from scratch (`Exp 17` `0.6795`), synthetic-heavy Fold-0 replay without rare-domain protection (`Exp 12` `0.7646`), and few-shot `3B` QLoRA on ~`454` rows (`Exp 06` `0.6853`).
3. **Why `0.85 -> 0.91` Stalled (`bottleneck_audit.py`):**
   - `16/29` errors in `0.8508` already have Gold in branch Top-`k` (**Oracle Top-`K` Ceiling = `0.8858`**) -> requires a dedicated **Cardinality + `P(sev >= 2)` Gate** (fixing `OverPred2nd` like `004`/`360` and `6/8` `sev=2` `False Safe` errors).
   - Completing **`Exp 19` Fold `4/4`** and merging all `5` long-context folds (`2304`-tok, `82` `sev=2` rows) into the `Exp 20` Meta-Dataset + `XGBoost Decider` is already staged on disk and ready whenever GPU training resumes.
