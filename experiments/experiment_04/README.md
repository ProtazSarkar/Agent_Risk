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
