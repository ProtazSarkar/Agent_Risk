# Experiment 15: Pure-Local `Out-of-Fold` Error-Audit NLI & Offline MiniLM Refiner

## What Was Done
* **Error Audit Dataset ([`build_error_audit_dataset.py`](build_error_audit_dataset.py)):** Extracted all **`163 / 568`** strictly unseen `Out-of-Fold` mistakes of `best_08403 + Experiment 11` (`0.7972` strict OOF `Task 2a`: `405` exact, `26` `False Safe`, `17` `False Risky`, `57` `Missed 2nd Domain`, `30` `Over-Predicted Extra 2nd Domain`, `33` `Domain Swaps`, with `Privacy` hallucinated `25` times).
* **Option 1 — Error-Audit Contrastive NLI ([`train_option1_pairwise_nli.py`](train_option1_pairwise_nli.py)):** Warm-started all `5` folds (`nli_fold{0..4}_best.pt`) using `Experiment 13`'s risky-only `HYPOTHESES_10` setup (`No Material Harm` & synthetic `V2` excluded after Fold-0 diagnostics caught interference) + `1.35` weighting on exact ensemble hallucinations/misses + `40` `domain_boundary_contrast.jsonl` pairs (`exp15_opt1_fold{0..4}_best.pt`, stitched into `exp15_opt1_5fold_oof_dev.npz`).
* **Option 2 — 100% Offline `all-MiniLM-L6-v2` Refiner ([`local_sense_refiner.py`](local_sense_refiner.py), [`eval_complete_local_pipeline.py`](eval_complete_local_pipeline.py)):** Replaced external Groq summaries with local MiniLM prototype cosine + structural anomaly extraction across all `143` `Development` examples.

---

## Observed Results
* **Option 2 (`LocalSenseRefiner` via MiniLM on `Dev`, `N = 143`):** `0.8100 (107/143)` Pure Local / `0.8508 (114/143)` inside `best_08403` (did not improve over raw `input_refiner`).
* **Option 1 (All `5` Folds `0..4` with `Out-of-Fold` Mean-Logit Shift Calibration, [`eval_full_5fold_exp15.py`](eval_full_5fold_exp15.py)):**
  * **Risky-Only Mean ROC-AUC:**
    * Full `568` `Out-of-Fold` (`319` risky): **`0.7426` (`Exp11 5F`) → `0.7919` (`Exp15 5F`, `+0.0493`)** (`Physical +0.0275`, `Privacy +0.0198`, `Security +0.0147`, `Financial +0.0496`, `Operational +0.0091`).
    * Full `Development` (`78` risky): **`0.7824` (`Exp11 5F`) → `0.8098` (`Exp15 5F`, `+0.0274`)** (`Privacy 0.8694 → 0.9239`, `Operational 0.7816 → 0.8497`, `Physical 0.8119 → 0.8409`, `Information Quality 0.3896 → 0.7403`).
  * **Strict Nested `5`-Fold `Out-of-Fold` (`568` scenarios):** `0.7934` (`4-Source`) → `0.7972 (405/568)` (`Exp11 5F`) → **`0.7993 (408/568)`** (`OOF winner alpha=0.75, w=0.25`; `a15=1.00, w=0.30` reached `0.7990` with `411/568` exact).
  * **Pure-Local Zero-API `Development` (`N = 143`):** `0.8030` (`4-Source`) / `0.8135 (108/143)` (`Exp11 5F`) → **`0.8170 (109/143)`** (`Exp15 5F`) / **`0.8205 (109/143)`** (`50/50 Exp11+Exp15`, fixing `AGENTRISK-031` to `1.00` and `AGENTRISK-319` to `0.50`).
  * **Inside `best_08403` (`Development`, `N = 143`):** **`0.8508 (113/143)`** (`Exp15 5F` calibrated: `Domain Swap` `7 → 6`, `O2 = 6`) / `0.8473 (113/143)` (`50/50`), vs locked `Experiment 11` **`0.8508 (114/143)`**.

---

## Conclusion
* All `5` folds confirmed strong representation gains (`+0.0493` `Out-of-Fold` Risky AUC, **`0.7993` strict 568-OOF Jaccard**, and **`0.8170`–`0.8205` Pure-Local `Development`**).
* Inside the `best_08403` + LLM hybrid ensemble, `submission/submission.zip` stays locked at `Experiment 11`'s `0.8508 (114/143)` (`Exp15 5F` tied `0.8508` at `113/143`), confirming that breaking past `0.85` into `0.88–0.91+` requires untruncated full-context reasoning (`Experiment 14` / `395M–435M+` or LLM teacher distillation) rather than further `149M` truncation-bound fine-tuning.
