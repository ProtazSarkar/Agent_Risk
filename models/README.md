# `models/` - Serialized Model Checkpoints

## 🎯 Purpose
The `models/` directory stores serialized model artifacts, tabular classifier checkpoints, and fine-tuned LoRA adapter weights. Heavy binary files are git-ignored to keep the repository lightweight.

---

## 📁 Directory Content
- **`best_08403/`**: Extracted verified best hybrid ensemble (`MAE = 0.3007`, `J2a = 0.8403`, `J2b = 0.7413`), containing fitted stackers/calibrators (`best_08403_bundle.joblib`), OOF/Dev signals (`signals_cache.npz`), copied prototype/bundle checkpoints (`checkpoints/`), and standalone `predict.py`.
- **`xgboost/`**: Serialized tabular risk classifiers (`risk_classifier.json` / `.bin`). Loaded at runtime by `XGBoostShield`.
- **`lora_adapters/`**: Checkpoints and adapter weights for fine-tuned open-source models (e.g., Llama 3 8B fine-tuned for structured DAG planning).

---

## 🔄 Bootstrapping Models
If no serialized model exists on disk, `XGBoostShield` automatically initializes a lightweight baseline heuristic classifier so pipelines and unit tests never fail due to missing model weights. To train a fresh model on your data:
```bash
python experiments/stage_01/02_train_xgboost.py
```

