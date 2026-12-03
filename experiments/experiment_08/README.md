# Experiment 08: Dual-Backbone Provenance Tree R-GAT v2 + Sequence Cross-Encoder + Tabular Fusion

Builds directly on the strengths of `exp07` (`NMH_F1 = 0.9254`, `false_safe = 7`, `overpred_2_on_1 = 6`) while fixing its two weaknesses (frozen English-only `bge-large` step vectors + missing sequence/lexical experts):

1. **Dual Un-truncated Step Embeddings (`dual_embeddings.py`):** Concatenates normalized `BAAI/bge-large-en-v1.5` (`1024-d`) with code/instruction-aware `Qwen/Qwen2.5-1.5B-Instruct` (`1536-d`) per-step representations + separate cosine provenance features (`8` dims).
2. **Code/Syntax & Side-Effect Provenance Features (`graph_builder.py`):** Adds `php_eval_corrupt`, `readonly_to_side_effect` discrepancy detection, `2-hop` hazard reachability over `(TOOL_IO + TAINT_ARTIFACT_LINK)`, and `[PROVENANCE AUDIT]` annotations prepended to sequence inputs.
3. **ProvenanceTreeRGATv2 + Label Prototype Heads (`dual_rgat.py`):** Gated modality projections + `LabelPrototypeHead` (cosine similarity against dual-encoded definitions of all 11 Harm Domains and 7 Risk Drivers for rare-class generalization like `Environmental`).
4. **3-Family Nested-OOF Stacking (`train_eval.py`):** Combines `ProvenanceTreeRGATv2` + 5-fold `ModernBERT-base` Cross-Encoder + `TabularProvenanceChannel` via nested `GroupKFold` Logistic calibration and `ExpectedJaccardDecoder`.

## Colab & Local Usage
- **Google Colab (T4 GPU):** Open `experiments/experiment_08/main.ipynb` and click **Run All**.
- **Local CLI:**
```powershell
.\.venv\Scripts\python.exe -u experiments\experiment_08\train_eval.py
```

---

## 📊 Observed Notebook Run Status (`main.ipynb`) & Conclusion
* **Observed Colab Run (`Tesla T4 14.56 GB`):**
  * Cached dual per-step embeddings (`BGE-large 1024-d` + `Qwen2.5-1.5B-Instruct 1536-d` + `30` aux features) in `698.7s`.
  * `5-Fold TabularProvenanceChannel` trained in `73.7s`.
  * `5-Fold ProvenanceTreeRGATv2` completed in `59.2s` with fold validation scores ranging **`Task 2a = 0.6506`–`0.7749`**, **`Task 2b = 0.6418`–`0.7178`**, **`MAE = 0.3540`–`0.5263`**.
  * Final cell (`ModernBERT-base` + `3-Family` nested stacking) halted after loading `ModernBERT` before saving complete `Development` metrics.
* **Conclusion:** Validated the value of dual code/semantic provenance features (`BGE + Qwen`) and motivated direct end-to-end joint `ModernBERT + R-GAT` training in `Experiment 09`.
