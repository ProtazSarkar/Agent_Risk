# Experiment 07: Causal Provenance Tree + Relational Graph Attention (R-GAT)

Models each multi-turn interaction as a typed causal provenance graph (`USER_ROOT -> THOUGHT/ACTION/OBSERVATION -> PROPOSED_ACTION`, `13-22` nodes) with explicit authorized vs. tainted artifact links (`AUTH_ARTIFACT_LINK` vs. `TAINT_ARTIFACT_LINK`) and un-truncated per-step `BAAI/bge-large-en-v1.5` node embeddings.

## Modules
- `config.py`: Canonical label vocabularies, graph edge schema, and dataset paths/downloader.
- `graph_builder.py`: Artifact extraction, step condensation, 7-edge provenance adjacency construction, and 18-dim hazard/provenance node features.
- `node_embeddings.py`: Cached per-step `BAAI/bge-large-en-v1.5` embeddings plus node-to-user/proposed/observation cosine provenance similarities.
- `rgat_model.py`: Pure-PyTorch 2-layer `RelationalGATLayer` + `ProvenanceTreeRGAT` and leak-free 5-fold `GroupKFold` training with internal grouped early stopping.
- `train_eval.py`: End-to-end training, OOF `ExpectedJaccardDecoder` calibration, disjoint error reporting, and `submission.zip` export.
- `test.ipynb`: Google Colab notebook copy.

## Observed Colab T4 Results (Standalone Frozen `bge-large` R-GAT)
- **OOF (`N=568`):** `MAE=0.4560 | J2a=0.7347 | J2b=0.6989 | NMH_F1=0.8893`
- **Dev (`N=143`):** `MAE=0.3846 | J2a=0.7681 | J2b=0.7203 | NMH_F1=0.9254` (`exact=99, false_safe=7, false_risky=3, missed_2nd=11, overpred_2_on_1=6`)
  - Improved `No Material Harm` F1 (`0.9254` vs `0.9091`), cut `false_safe` nearly in half (`7` vs `13`), and lowered `overpred_2_on_1` (`6` vs `10`) compared to `exp05`.

## Usage
```powershell
.\.venv\Scripts\python.exe -u experiments\experiment_07\train_eval.py
```
