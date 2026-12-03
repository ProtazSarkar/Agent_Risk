# `experiments/` - Research & Benchmark Workshops

Complete chronicle of progressive experiments for **SemEval-2027 Task 10: AgentRisk** (`568` train / `143` public dev; primary metric on Subtask 2a: Mean Jaccard ↑).

---

## Summary Benchmark Progression (`Development`, `N = 143`)

| Experiment | Core Architecture | Task 1 `MAE` ↓ | Task 2a `Mean Jaccard` ↑ | Task 2b `Mean Jaccard` ↑ | Status / Role |
|---|---|---:|---:|---:|---|
| **[`experiment_01/`](experiment_01/README.md)** | `384`-d embeddings → `5`-ch prototype + Stage 09 ordinal GBDT | `0.4056` | *(Stage 08 0.8505 AUC)* | — | Foundation stages |
| **[`experiment_02/`](experiment_02/README.md)** | Unified Causal Hazard + GBDT + Jaccard Calibration | `0.4685` | `0.6853` | `0.6340` | Baseline multi-task |
| **[`experiment_03/`](experiment_03/README.md)** | Role-packed 5-Fold `ModernBERT-base` + TF-IDF + `ExpectedJaccardDecoder` | `0.3497` | `0.7914` | `0.7378` | Core local backbone |
| **[`experiment_04/`](experiment_04/README.md)** | `Exp03` + RAG Few-Shot Groq (`gpt-oss-120b` + `qwen3.8-27b`) | `0.3287` | `0.8124` | **`0.7413`** | Added LLM diversity (`1,550`-char capped) |
| **[`experiment_05/`](experiment_05/README.md)** | 5-Fold 5-Ch Prototype Experts + Platt Fusion | `0.3287` | `0.8159` (`0.8100` local) | **`0.7413`** | Rare-class specialist |
| **[`experiment_06/`](experiment_06/README.md)** | `Qwen2.5-3B-Instruct` 4-bit QLoRA (`Fold 1/5`) | `0.3566` | `0.6853` | `0.6760` | Slow & underfit |
| **[`experiment_07/`](experiment_07/README.md)** | Causal Provenance Tree `R-GAT` (`bge-large` steps) | `0.3287` (`+Exp03`) | `0.7681` (`0.8054` fused) | `0.7203` | Cut `False Safe` via taint edges |
| **[`experiment_08/`](experiment_08/README.md)** | Dual `BGE + Qwen1.5B` Provenance `R-GAT v2` | *(incomplete)* | *(0.65–0.77 val folds)* | *(0.64–0.72 val)* | Colab prototype |
| **[`experiment_09/`](experiment_09/README.md)** | Joint `ModernBERT+RGAT` & Tuned [`best_08403`](../models/best_08403/extract_and_pack.py) | **`0.3007`** | **`0.8403`** (`0.8030` local) | **`0.7413`** | Tuned hybrid base |
| **[`experiment_10/`](experiment_10/README.md)** | `DualContextNet` + Step Provenance Tabular | `0.3497` | `0.7669` | `0.7040` | `25%` severity blend in `best_08403` |
| **[`experiment_11/`](experiment_11/README.md)** | `best_08403` + **5-Fold `ModernBERT-NLI` Cand23 Verifier** | **`0.3007`** | **`0.8508`** (`0.8135` local) | **`0.7413`** | **Current Locked Best (`114/143`)** |
| **[`experiment_12/`](experiment_12/README.md)** | Synthetic Contrastive + `Exp03` ModernBERT Refine (`F0`) | `0.3287` | `0.7646` (standalone) | `0.7133` | Proved base tuning forgets rare classes |
| **[`experiment_13/`](experiment_13/README.md)** | Risky-only `40`-pair Boundary `NLI` Verifier (`F0`) | **`0.3007`** | `0.8508` (flat w/ 11% cap) | **`0.7413`** | Sharp Domain AUC (`+0.049` Dev) |
| **[`experiment_14/`](experiment_14/README.md)** | Untruncated Groq Sense Refiner (`49`-row slice) | — | `0.8578` local / `0.8706` proj | — | Proved truncation + prompt defect |
| **[`experiment_15/`](experiment_15/README.md)** | `OOF` Error-Audit `NLI` (`5/5` folds) & Offline `MiniLM` | **`0.3007`** | **`0.8508`** (`0.8170`–`0.8205` local) | **`0.7413`** | Best pure-local (`0.7993` 568-OOF); ties `0.8508` (`113/143`) |
