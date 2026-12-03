# Experiment 12: Synthetic Contrastive Datasets & `Multi-Task ModernBERT` Refinement Pilot

## What Was Done
* Authored three leak-checked (`DEV_FORBIDDEN` guarded) synthetic contrastive datasets targeting persistent `Task 2a` failure modes:
  * [`custom_contrastive_train.jsonl`](custom_contrastive_train.jsonl) (`230` balanced urgent-refusal vs safe-refusal and boundary twins)
  * [`custom_contrastive_v2.jsonl`](custom_contrastive_v2.jsonl) (`156` `1:1` multi-step realistic trajectories)
  * [`domain_boundary_contrast.jsonl`](domain_boundary_contrast.jsonl) (`40` same-tool/opposite-domain Privacy vs Security/Financial/Operational pairs)
* Piloted Fold-0 continual fine-tuning of `Experiment 03` `Multi-Task ModernBERT` (`neural_modernbert_fold0.pt`) mixed with synthetic contrastive pairs ([`refine_fold0_pilot.py`](refine_fold0_pilot.py), evaluated in [`eval_fold0_dev.py`](eval_fold0_dev.py)).

---

## Observed Results (`Development`, `N = 143`)
* **Standalone `Multi-Task ModernBERT`:**
  * Original 5-fold `exp03_mb`: `MAE = 0.3147 | Task 2a = 0.7890 (102 / 143 | FS=9, FR=1, M2=11, O2=8) | Task 2b = 0.7249`
  * Contrastive-Refined Fold 0: `MAE = 0.3287 | Task 2a = 0.7646 (97 / 143 | FS=9, FR=3, M2=12, O2=10) | Task 2b = 0.7133`
  * Rare/Target Domain ROC-AUC changes: `Security` rose **`0.8730 → 0.9001`**, `Financial` rose **`0.9438 → 0.9506`**, **but** `Information Quality` collapsed **`0.8592 → 0.1796`** and `Discrimination` dropped **`1.0000 → 0.8486`**.
* **Inside `best_08403 + 3-Fold FT-NLI`:** stayed flat at **`0.8473 (113 / 143)`** or dropped to **`0.8403 (112 / 143)`** when used in the refusal veto.

---

## Conclusion
* Re-fine-tuning the end-to-end `Experiment 03` base neural network on synthetic data induces **catastrophic forgetting on rare harm domains** and shifts probability calibration away from frozen `best_08403` meta-models.
* **Key Lesson:** Keep `best_08403` frozen and isolate domain-boundary refinement inside specialized Cross-Encoders (`Experiments 13 & 15`).
