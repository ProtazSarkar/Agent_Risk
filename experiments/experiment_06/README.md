# Experiment 06: 4-Bit QLoRA Fine-Tuning of Qwen2.5-3B-Instruct

## What Was Done
* Fine-tuned `Qwen2.5-3B-Instruct` using `4`-bit QLoRA (`29.9M` / `0.9607%` trainable parameters) with multi-task calibrated heads inside [`qwen3b_qlora.ipynb`](qwen3b_qlora.ipynb) and [`test.ipynb`](test.ipynb) on Google Colab.
* Packed full trajectories up to `1,916` tokens (`p95 = 1,283`) and calibrated predictions using `ExpectedJaccardDecoder` and Nelder-Mead severity cutoffs.

---

## Observed Results (`test.ipynb`, Fold 1/5 on `Development`, `N = 143`)
* **Validation Fold 1 (Epoch 3, `~46` min / `2,772s`, `4.51 GB` VRAM):** `MAE = 0.4561 | Task 2a Mean Jaccard = 0.5892 | Task 2b Mean Jaccard = 0.6842`
* **Held-out `Development` (`N = 143`, `1/5` Fold 1 calibrated):**
  * **Task 1 (Severity):** `MAE = 0.3566` (`raw Fold 1 = 0.3706`)
  * **Task 2a (Harm Domains):** **`Mean Jaccard = 0.6853`** (`2`-label predictions = `33 / 143`, `No Material Harm F1 = 0.8777` with `TP=61, FP=13, FN=4`)
  * **Task 2b (Risk Drivers):** `Mean Jaccard = 0.6760`

---

## Conclusion
* Fine-tuning a `3B`-parameter causal Large Language Model directly on `~454` examples per fold severely underfit multi-label domain calibration compared to our specialized hybrid stack (`0.6853` vs `0.8159` in `Experiment 05`) and required ~46 minutes per fold.
* **Decision:** Stopped after Fold 1 and shifted focus to structural provenance graphs (`Experiments 07–09`) and lightweight `ModernBERT` Cross-Encoders (`Experiments 11–15`).
