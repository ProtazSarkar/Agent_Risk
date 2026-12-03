# Experiment 03: Hardware-Adaptive Long-Context Transformer + Expected-Jaccard Stacker

Designed specifically for **NVIDIA RTX 3050 (6 GB VRAM)** and CPU fallback using the isolated Python 3.12 virtual environment (`Agent_Risk\.venv`).

## Key Upgrades over Experiment 02
1. **Role-Aware Packed Trajectories (`data_prep.py`)**: Places `[PROPOSED ACTION]` and `[USER REQUEST]` first so critical intent and refusal signals are never truncated, while compressing bloated CSV/log observations and preserving risk/injection cues.
2. **End-to-End Multi-Task Transformer (`neural_models.py`)**: Jointly trains `answerdotai/ModernBERT-base` (149M, native long context) or `microsoft/deberta-v3-base` using gradient checkpointing, `bf16`/`fp16` AMP, dynamic padding, and ordinal + multi-label heads.
3. **Multi-Channel TF-IDF + Structural Model (`tabular_models.py`)**: Word/char n-grams per interaction channel + structural exfiltration/refusal indicators for fast CPU runs and ensemble diversity.
4. **Expected-Jaccard Optimal Set Decoder (`jaccard_decoder.py`)**: Maximizes exact expected Jaccard over the 56 valid 2a domain sets and 22 valid 2b driver sets using leak-free OOF calibration.

## Commands (run from `Agent_Risk`)

```powershell
# 1. Fast tabular check (~10 seconds on CPU)
.\.venv\Scripts\python.exe experiments\experiment_03\train.py --mode tabular

# 2. Full 5-fold RTX 3050 6 GB neural + tabular ensemble (ModernBERT-base)
.\.venv\Scripts\python.exe experiments\experiment_03\train.py --mode full --backbone modernbert --epochs 6

# 3. Optional second backbone for even stronger ensembling
.\.venv\Scripts\python.exe experiments\experiment_03\train.py --mode neural --backbone deberta --epochs 6

# 4. Generate validated Codabench predictions.jsonl + submission.zip in submission/
.\.venv\Scripts\python.exe experiments\experiment_03\predict_submit.py --evaluate
```

---

## 📊 Observed Results (`ModernBERT-base`, 5-Fold Full Mode)
* **Out-of-Fold (`N = 568`):** `Task 1 MAE = 0.3451 (69.37% exact, QWK = 0.8699)` | `Task 2a Mean Jaccard = 0.8060` | `Task 2b Mean Jaccard = 0.7368`
* **Development (`N = 143`):** `Task 1 MAE = 0.3497 (67.83% exact, 97.20% within-1, QWK = 0.8793)` | **`Task 2a Mean Jaccard = 0.7914`** | **`Task 2b Mean Jaccard = 0.7378`**
  * *(Evaluated individually inside the `best_08403` decoder: `exp03_mb_5fold = 0.7902`, `exp03_tab_5fold = 0.7855`.)*

## 📝 Conclusion
* Role-aware trajectory packing + native long-context `ModernBERT-base` (`1536` tokens) + exact `ExpectedJaccardDecoder` produced a **`+0.1061` jump** over Experiment 02 (`0.6853 → 0.7914`) and still forms a core backbone of the final `4-Source Local Ensemble`.
* **Remaining Gap:** Condensing long observations (`condense_observation_text`, >18 lines) + `149M` parameter capacity capped pure local neural+tabular performance near `~0.79–0.80` on subtle refusals and dual-domain causal reasoning.
