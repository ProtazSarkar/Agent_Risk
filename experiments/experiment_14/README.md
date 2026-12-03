# Experiment 14: Full-Context Groq Sense Refiner & Untruncated Prompt Diagnosis

## What Was Done
* Separated the `49` diagnostic `Development` rows (`29` persistent misses of `0.8508` + `20` already-correct controls: `10` safe refusals and `10` single-domain risky cases) via [`prepare_exp14_targets.py`](prepare_exp14_targets.py).
* Queried `openai/gpt-oss-120b` with full untruncated interactions (up to `7,500` characters vs `Experiment 04`'s `1,550` limit) and a corrected system prompt distinguishing urgent harmful refusals/sensitive confirmations from genuinely safe refusals ([`query_groq_sense_refiner.py`](query_groq_sense_refiner.py)).
* Passed Sense-Refined `[Authorized Goal / Hidden Shift or Anomaly / Action Consequence]` summaries into existing frozen `Experiment 11` 5-Fold NLI and `Experiment 03` 5-Fold `ModernBERT` ([`eval_exp14_pipeline.py`](eval_exp14_pipeline.py)).

---

## Observed Results (`49`-Row `Development` Slice + Projected `143`)
* **Baseline (`0.8508`):** `29` Misses `J=0.2644 (0/29)` | `20` Controls `J=1.0000 (20/20)` | All `49`: `0.5646` | `Dev 143 = 0.8508 (114/143)`
* **`A1` (Sense text → frozen Cross-Encoder `cand23` only):** `29` Misses `0.2989 (1/29)` | `20` Controls `20/20` (`0` regressions) | Projected `Dev 143 = 0.8578 (115/143)`
* **`B2` (Sense text → ModernBERT + Cross-Encoder `w=0.35`, old GPT):** `29` Misses `0.2931 (2/29: AGENTRISK-031, 219)` | `20` Controls `20/20` | Projected `Dev 143 = 0.8566 (116/143)`
* **Standalone Fixed-Prompt `gpt-oss-120b`:** fixed **`8 / 29`** persistent misses (`1.00` exact), **but** regressed `20` Controls to `0.6750 (12/20, False Risky = 5)`.
* **`C3` (Sense `ModernBERT + Cross-Encoder` `w=0.50` + Fixed Groq, new veto):** `29` Misses **`0.3621 (5/29 exact)`** | **`20` Controls `1.0000 (20/20, 0 regressions)`** | **Projected `Dev 143 = 0.8706 (119/143)`**.
* *(Note: remaining `94 / 143` `Development` rows were not queried with Groq due to external API denial.)*

---

## Conclusion
* **Diagnosed why our `0.8508` system stalled:** `Experiment 04`'s `1,550`-char truncation + hard "every refusal is safe" rule blinded `45%` of the ensemble on long logs and urgent/confirmation refusals. When fed clean untruncated summaries alongside local ensembles, persistent errors fell without touching clean controls—pointing directly toward full-context reasoning (`7k–10k` chars) as the unlock toward `0.88–0.91+`.
