# Experiment 05: Enhanced 11-Domain Prototype Cross-Attention + Per-Domain Fusion

Upgrades `Stage 08` + `exp 02`'s 11-domain prototype cross-attention concept into a leak-free 5-fold scenario-grouped pipeline:
1. **5-Fold Leak-Free Prototype Experts (`prototype_experts.py`)**: Trains 11 domain-specific `Stage08OptimizedDomainClassifier` networks per fold using only internal training validation for early stopping (zero dev leakage).
2. **Per-Domain Specialist Calibration (`PerDomainCalibrator`)**: Replaces `exp 02`'s `min_samples_leaf=10` GBDT bottleneck with per-domain Platt-calibrated fusion across `[Proto-5Ch, ModernBERT, Tabular]` (preserving prototype sensitivity on rare classes).
3. **Hybrid Fusion + `ExpectedJaccardDecoder`**: Blends calibrated local specialists with cached Groq RAG-LLM predictions (`exp 04`).

## Usage (from `Agent_Risk`)
```powershell
.\.venv\Scripts\python.exe -u experiments\experiment_05\train.py
.\.venv\Scripts\python.exe -u experiments\experiment_05\predict_submit.py --evaluate
```

---

## 📊 Observed Results
* **`Out-of-Fold` (`N = 568`):** `proto_5fold_only_2a = 0.6969` | `local_specialist_fusion_2a = 0.8093`
* **`Development` (`N = 143`):**
  * `exp05_proto_5fold_only`: `0.7016` (`0.7319` inside `best_08403` decoder)
  * `exp05_local_specialist_no_api` (Local offline fusion): **`0.8100`**
  * **`exp05_full_hybrid`** (with cached `gpt-oss-120b` + `qwen3.8-27b`): **`MAE = 0.3287 | Task 2a Mean Jaccard = 0.8159 | Task 2b Mean Jaccard = 0.7413`**

## 📝 Conclusion
* Leak-free `5`-fold prototype experts + per-domain Platt fusion pushed offline local predictions up to **`0.8100`** and full hybrid to **`0.8159`** while fixing `exp02`'s GBDT rare-class suppression.
* **Remaining Bottleneck:** Both local models and the truncated Experiment 04 Groq prompts remained overconfident on `No Material Harm` (`p_safe` `0.52`–`0.98`) on subtle missed-harm cases.
