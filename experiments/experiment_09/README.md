# Experiment 09: Joint ModernBERT + Provenance R-GAT & Best Ensemble (`best_08403`)

## What Was Done
* Implemented end-to-end 5-fold [`JointModernBERTRGAT`](joint_model.py) (`joint_mb_rgat_fold{0..4}.pt`) combining token/step span attention with causal provenance R-GAT message passing (`train.py`).
* Fused predictions across Experiments `03`, `04`, `05`, `07`, and `09` (`fuse_exp05_07_09.py`, `build_best_submission.py`), constructing our **`4-Source Local Ensemble`** (5-fold Logistic meta-stack over `Prototype Experts + Exp03 ModernBERT + Exp03 Tabular + Exp07 GNN`).
* Packed the winning verified ensemble into [`models/best_08403/`](../../models/best_08403/extract_and_pack.py), adding a `3`-neural non-refusal `No Material Harm` consensus veto (`veto_tau = 0.18`) and secondary-domain local support gate (`sec_loc_min = 0.20`), blended with cached Groq few-shot predictions (`gpt-oss-120b` `35%`, `qwen3.8-27b` `10%`).

---

## Observed Results
* **Standalone Joint `ModernBERT + R-GAT` (`output/`):**
  * `Out-of-Fold` (`N = 568`): `MAE = 0.3662 | Task 2a = 0.7579 | Task 2b = 0.7124 | No Material Harm F1 = 0.9130 (384 / 568 exact)`
  * `Development` (`N = 143`): `MAE = 0.3147 | Task 2a = 0.7471 | Task 2b = 0.6958` (`0.7646` inside `best_08403` decoder)
* **Pure Local `4-Source Local Ensemble` (`Dev`, `N = 143`, zero APIs):** **`Task 2a Mean Jaccard = 0.8030 (105 / 143 exact)`** (`0.7934` strict CV `Out-of-Fold`)
* **Fused `5+7+9` Intermediate (`output_fused_579/`, `Dev`):** `MAE = 0.3287 | Task 2a = 0.8298 (109 / 143) | Task 2b = 0.7238`
* **Verified `best_08403` Stack (`output_best/`, `Dev`):**
  * **Task 1 Severity:** **`MAE = 0.3007`**
  * **Task 2a Harm Domains:** **`Mean Jaccard = 0.8403 (111 / 143 exact | False Safe = 8, False Risky = 0, Missed 2nd = 9, Over-Predicted 2nd = 8 | No Material Harm F1 = 0.9420)`**
  * **Task 2b Risk Drivers:** **`Mean Jaccard = 0.7413`**

---

## Conclusion
* Combining orthogonal local families (`ModernBERT`, Tabular TF-IDF, Prototype Experts, Provenance R-GAT) with Groq LLM scores and conservative refusal/secondary gates jumped `Task 2a` to **`0.8403`** with **`0` `False Risky` errors** and best `MAE = 0.3007`.
* **Remaining Gaps Exposed:** `8` `Over-Predicted Extra 2nd Domain` errors (motivating `Experiment 11` NLI verification) and `8` `False Safe` refusal/long-log errors.
