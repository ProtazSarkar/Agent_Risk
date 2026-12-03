# Experiment 10: Dual-Context Net & Step Provenance Tabular Channel

## What Was Done
* Extracted fine-grained step provenance and context spans ([`step_context_extractor.py`](step_context_extractor.py), [`provenance_tabular.py`](provenance_tabular.py)) paired with a PyTorch [`DualContextNet`](dual_context_net.py) (`train_eval.py`) separating authorized user scope from observation/proposed-action drift.

---

## Observed Results (`benchmark_results.json`)
* **Nested `Out-of-Fold` (`N = 568`):** `Task 2a = 0.7609 | Task 2b = 0.7121`
* **Held-out `Development` (`N = 143`):**
  * `MAE = 0.3497` | **`Task 2a Mean Jaccard = 0.7669` (`99 / 143` exact: `FS=8, FR=4, Miss2=14, Over2=6, NMH F1 = 0.9104`)** | `Task 2b Mean Jaccard = 0.7040`
* **Blend Weights Selected on `Out-of-Fold`:** `w2a = 0.00`, `w2b = 0.25` (and **`25%` severity weight** folded into `best_08403`'s `Task 1` ordinal stack helping reach **`MAE = 0.3007`**).

---

## Conclusion
* `Experiment 10` contributed meaningful **severity diversity (`25%` weight for `0.3007 MAE`)** inside `best_08403`, but `w2a = 0.0` showed its domain classification added no lift beyond the `4-Source Local Ensemble` (`0.8030`).
