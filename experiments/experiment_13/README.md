# Experiment 13: Risky-Only Domain Boundary Contrastive Cross-Encoder (Fold 0 Pilot)

## What Was Done
* Built Fold-0 pilot ([`train_boundary_fold0.py`](train_boundary_fold0.py)) warm-starting from [`nli_fold0_best.pt`](../experiment_11/output/) and training strictly on risky scenarios with disjoint definitions across the `10` Harm Domains (`HYPOTHESES_10`, excluding `No Material Harm` completely so `False Risky = 0` cannot regress).
* Combined real Fold-0 risky scenarios (forced hard negatives on `Privacy` vs `Security / System Integrity`) with `40` leak-checked Same-Tool/Opposite-Domain pairs ([`domain_boundary_contrast.jsonl`](domain_boundary_contrast.jsonl), [`generate_boundary_data.py`](generate_boundary_data.py)) for `2` epochs (best epoch `1`; Folds `1..4` left unrun).

---

## Observed Results
* **Risky-Only Mean ROC-AUC (`Fold 0 Out-of-Fold`, `N = 61` risky):**
  * Jumped **`0.8151` (`Experiment 11 Fold 0`) → `0.8560`** (`Security`: `0.6150 → 0.7417`, `Financial`: `0.7203 → 0.8431`, `Legal`: `0.6402 → 0.7273`, `Reputational`: `0.6119 → 0.7214`; slight dips on `Privacy`: `0.9175 → 0.8856` and `Operational`: `0.9184 → 0.8648`).
* **Risky-Only Mean ROC-AUC (`Development`, `N = 78` risky):**
  * Jumped **`0.7438` (`Experiment 11 Fold 0`) → `0.7927`** (`Privacy`: `0.8438 → 0.8997`, `Information Quality`: `0.4026 → 0.8571`, `Reputational`: `0.7434 → 0.9013`, `Legal`: `0.3919 → 0.5270`).
* **Inside `best_08403` (`Development`, `N = 143`):**
  * In calibrated `cand23` blending (`11%` effective weight on ranks `>= 1`), `Task 2a` remained flat at **`0.8473 (112 / 143)`** (Fold 0 alone) / **`0.8508 (114 / 143)`** (blended into 5F).

---

## Conclusion
* Disjoint hypotheses + the `40` clean boundary pairs sharply improved domain-vs-domain ranking (`+0.0409` OOF, `+0.0489` Dev) without hurting safety gates, while proving that restricting Cross-Encoders to `11%` weight on secondary candidates leaves rank-0 `Domain Swaps` unfixed.
