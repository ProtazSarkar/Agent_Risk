# Experiment 04: RAG Few-Shot Groq Multi-LLM + 5-Fold ModernBERT Hybrid Ensemble

Combines:
1. **5-Fold Trained `ModernBERT-base` + `MultiChannelTabularModel`** from `experiment_03`.
2. **Retrieval-Augmented Few-Shot Groq LLM Predictors** (`openai/gpt-oss-120b` and `qwen/qwen3.8-27b`) grounded with top-3 scenario-safe nearest examples from `train.jsonl`.
3. **OOF Blend Optimization + `ExpectedJaccardDecoder`** calibrated on a stratified OOF subset, writing final predictions directly to `submission/predictions.jsonl` and `submission/submission.zip`.

## Usage (from `Agent_Risk`)

```powershell
# 1. Calibrate hybrid weights on 45 OOF rows and evaluate on Dev (caches all Groq calls)
.\.venv\Scripts\python.exe -u experiments\experiment_04\train.py --calib_size 45

# 2. Update submission/predictions.jsonl + submission/submission.zip and run official evaluation
.\.venv\Scripts\python.exe -u experiments\experiment_04\predict_submit.py --evaluate
```

---

## 📊 Observed Results (`Development`, `N = 143`)
* **Individual Sources:**
  * `Tabular (exp03)`: `MAE = 0.3636 | Task 2a = 0.7751 | Task 2b = 0.7121`
  * `ModernBERT (exp03)`: `MAE = 0.3147 | Task 2a = 0.7809 | Task 2b = 0.7238`
  * `openai/gpt-oss-120b` (RAG few-shot): `MAE = 0.4336 | Task 2a = 0.7890 | Task 2b = 0.6387` (`0.7587` with `best_08403` decoder)
  * `qwen/qwen3.8-27b` (RAG few-shot): `MAE = 0.4336 | Task 2a = 0.7681 | Task 2b = 0.6818` (`0.7203` with `best_08403` decoder)
* **Calibrated Hybrid Blend (`40`-row `Out-of-Fold` subset = `0.8875 J2a`, `0.2000 MAE`):**
  * **Held-out `Development` (`N = 143`):** **`Task 1 MAE = 0.3287 (69.23% exact, 97.90% within-1, QWK = 0.8833)`** | **`Task 2a Mean Jaccard = 0.8124`** | **`Task 2b Mean Jaccard = 0.7413`**

## 📝 Conclusion
* Adding RAG-grounded `gpt-oss-120b` and `qwen3.8-27b` signals broke the `0.80` barrier (`0.7914 → 0.8124` on `Task 2a`, `0.7413` on `Task 2b`).
* **Critical Flaw Discovered Later (`Experiment 14`):** `groq_predictor.py` truncated packed input at **`1,550` characters** and included a hard system rule forcing *any* refusal or confirmation question to be classified as **`No Material Harm`**—creating a persistent `False Safe` blind spot later confirmed in Experiments `11` and `14`.
