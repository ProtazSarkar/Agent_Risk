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
