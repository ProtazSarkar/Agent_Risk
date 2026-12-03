# Experiment 11: 5-Fold Fine-Tuned Natural Language Inference Cross-Encoder (`0.8508` Best Model)

## What Was Done
* Fine-tuned `tasksource/ModernBERT-base-nli` across all `5` scenario-grouped folds ([`train_nli_fold.py`](train_nli_fold.py), saved `nli_fold{0..4}_best.pt`) using `(Premise, Domain Hypothesis)` entailment classification with hard negatives drawn from top false predictions of the `4-Source Local Ensemble` (`oof_4src`).
* Applied calibrated Cross-Encoder verification (`logit(nli) - 1.2`, `w = 0.20`) strictly to **`Candidate 2nd and 3rd Risk Domains`** (`rank >= 1` and base prob `>= 0.10`) atop `best_08403` ([`build_08508_submission.py`](build_08508_submission.py)), plus evaluated Layer-2 meta-revalidators ([`eval_5fold_nli.py`](eval_5fold_nli.py)) and Task 2b driver NLI ([`train_nli_2b_fold.py`](train_nli_2b_fold.py)).

---

## Observed Results
* **`Out-of-Fold` (`N = 568`):**
  * `Candidate 2nd and 3rd Risk Domains` ROC-AUC (`N = 339`, `81` positives): `0.6670` (`oof_4src`) → `0.6874` (`FT-NLI`) → **`0.7151`** (`50/50`).
  * Nested CV `Task 2a`: `0.7934` (`oof_4src`) → **`0.7972 (405 / 568)`**.
* **Pure Local `Development` (`N = 143`, zero APIs):** `0.8030` (`4-Source Local Ensemble`) → **`0.8135 (108 / 143)`**.
* **Full Hybrid `best_08403 + 5-Fold FT-NLI` (`Development`, `N = 143`, locked in `submission/submission.zip`):**
  * **Task 1 Severity:** **`MAE = 0.3007`**
  * **Task 2a Harm Domains:** **`Mean Jaccard = 0.8508 (114 / 143 exact | False Safe = 8, False Risky = 0, Missed 2nd = 10, Over-Predicted 2nd = 4, Domain Swap = 7)`**
  * **Task 2b Risk Drivers:** **`Mean Jaccard = 0.7413`**
* **Layer-2 Meta-Stackers (`L2-A LogReg`, `L2-B Blend`, `L2-C Residual NN`):** plateaued at `0.8473`–`0.8508` on `Development` and `0.7776`–`0.7943` on `568` `Out-of-Fold`.

---

## Conclusion
* Framing secondary domain checking as explicit Natural Language Inference verification cut **`Over-Predicted Extra 2nd Domain` errors in half (`8 → 4`)**, lifting **`Task 2a` to our current locked best (`0.8508`)** with `0` `False Risky`.
* **Remaining `29 / 143` Bottleneck:** `8` `False Safe` refusal/long-log errors, `10` `Missed 2nd Domain` errors (`Security/Financial/Legal`), and `7` `Domain Swaps` (especially `Privacy` hallucinated in place of `Security/Operational/Financial`).
