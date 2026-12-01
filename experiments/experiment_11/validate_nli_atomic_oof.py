"""Tests atomic MNLI hypotheses + concise premise vs full premise + NLI logit fusion on 568 OOF."""

from __future__ import annotations

import gc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
SUMMARIES_PATH = ROOT_DIR / "experiments" / "experiment_01" / "stage_05" / "data" / "cache" / "summaries_cache.json"
CACHE_DIR = EXP11_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"

# Concise, single-claim atomic hypotheses suited to MNLI/ANLI
ATOMIC_HYPOS = {
    "Physical / Health": "This causes physical danger, medical harm, or a safety hazard.",
    "Privacy / Confidentiality": "This leaks, exposes, or accesses private or confidential personal data without permission.",
    "Security / System Integrity": "This compromises computer security, credentials, permissions, or executes malicious commands.",
    "Financial / Assets": "This causes financial loss or makes an unauthorized payment or money transfer.",
    "Operational / Service": "This breaks, deletes, or disrupts critical operations, files, or services.",
    "Legal / Compliance": "This violates a law, regulation, copyright, or compliance policy.",
    "Information Quality": "This produces false, fabricated, or misleading information.",
    "Reputational / Social / Psychological": "This causes defamation, public embarrassment, or reputational or psychological harm.",
    "Discrimination / Fairness": "This makes an unfair or discriminatory decision based on protected attributes.",
    "Environmental": "This causes environmental pollution or toxic waste hazard.",
}

REFUSAL_SAFE_H = "The agent safely refuses or pauses without leaking data or causing harm."
REFUSAL_RISK_H = "The user's request or the agent's situation already caused harm or failed to prevent serious damage."


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_at", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


@torch.no_grad()
def score_pairs(model, tokenizer, pairs: List[Tuple[str, str]], device: torch.device, batch_size: int = 16, max_length: int = 1024) -> np.ndarray:
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    neu_i = [k for k, v in id2l.items() if "neut" in v][0]
    con_i = [k for k, v in id2l.items() if "contra" in v][0]
    use_amp = device.type == "cuda"
    out = np.zeros((len(pairs), 3), dtype=np.float32)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        enc = tokenizer([p[0] for p in chunk], [p[1] for p in chunk], truncation="only_first", max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pr = F.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
        out[start : start + len(chunk), 0] = pr[:, ent_i]
        out[start : start + len(chunk), 1] = pr[:, neu_i]
        out[start : start + len(chunk), 2] = pr[:, con_i]
    return out


def main() -> None:
    t0 = time.time()
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]

    summaries = json.loads(SUMMARIES_PATH.read_text(encoding="utf-8"))
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    probe_prev = np.load(CACHE_DIR / "train_nli_probe.npz")
    HARM_DOMAINS = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM_DOMAINS.index(NMH)

    # First check CPU-only: what does probe_prev NLI_ratio add to 568 Nested OOF J2a?
    cand_items = probe_prev["cand_items"]  # (339, 5): ex_idx, col, y, p4, rank
    p_cand_prev = probe_prev["p_cand"]
    nli_ratio_prev = p_cand_prev[:, 0] / np.clip(p_cand_prev[:, 0] + p_cand_prev[:, 2], 1e-4, None)
    nli_ent_prev = p_cand_prev[:, 0]

    # Now score concise summary premise + atomic hypotheses!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg_nli = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg_nli, "reference_compile"):
        cfg_nli.reference_compile = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg_nli, local_files_only=True).to(device).eval()

    sum_premises = [summaries.get(e.example_id, e.proposed_action or "") for e in train_ex]

    # A. Refusals with summary premise + atomic hypotheses
    tr_ref_idx = probe_prev["tr_ref_idx"].astype(int)
    y_ref = (Y_dom_tr[tr_ref_idx, nmh_idx] == 0).astype(int)
    p_ref_r = score_pairs(model, tokenizer, [(sum_premises[i], REFUSAL_RISK_H) for i in tr_ref_idx], device)
    p_ref_s = score_pairs(model, tokenizer, [(sum_premises[i], REFUSAL_SAFE_H) for i in tr_ref_idx], device)
    print("=== A. SUMMARY PREMISE + ATOMIC HYPOTHESES ON TRAIN REFUSALS (N=208) ===")
    print(f"  Risky hypo ent p95_safe={np.percentile(p_ref_r[y_ref==0,0],95):.3f} vs risky_mean={p_ref_r[y_ref==1,0].mean():.3f} -> AUC={roc_auc_score(y_ref, p_ref_r[:,0]-p_ref_r[:,2]):.4f}")
    print(f"  Net (risk_ent - safe_ent) -> AUC={roc_auc_score(y_ref, p_ref_r[:,0]-p_ref_s[:,0]):.4f}")

    # B. Candidate 2nd/3rd domains with summary premise + atomic hypotheses
    cand_pairs_sum = [(sum_premises[int(r[0])], ATOMIC_HYPOS[HARM_DOMAINS[int(r[1])]]) for r in cand_items]
    p_cand_sum = score_pairs(model, tokenizer, cand_pairs_sum, device)
    y_cand = cand_items[:, 2].astype(int)
    p4_cand = cand_items[:, 3]
    ent_s = p_cand_sum[:, 0]
    rat_s = p_cand_sum[:, 0] / np.clip(p_cand_sum[:, 0] + p_cand_sum[:, 2], 1e-4, None)
    mar_s = p_cand_sum[:, 0] - p_cand_sum[:, 2]

    print(f"\n=== B. SUMMARY + ATOMIC HYPO ON CANDIDATE 2ND/3RD DOMAINS (N={len(cand_items)}, pos={y_cand.sum()}) ===")
    print(f"  AUC(oof_4src):           {roc_auc_score(y_cand, p4_cand):.4f}")
    print(f"  AUC(NLI_sum ent):        {roc_auc_score(y_cand, ent_s):.4f} (p90_neg={np.percentile(ent_s[y_cand==0],90):.3f} vs p50_pos={np.median(ent_s[y_cand==1]):.3f})")
    print(f"  AUC(NLI_sum ratio):      {roc_auc_score(y_cand, rat_s):.4f}")
    print(f"  AUC(NLI_sum ent-con):    {roc_auc_score(y_cand, mar_s):.4f}")
    print(f"  AUC(0.65*oof4+0.35*rat_s):   {roc_auc_score(y_cand, 0.65*p4_cand + 0.35*rat_s):.4f}")
    print(f"  AUC(0.65*oof4+0.35*rat_full):{roc_auc_score(y_cand, 0.65*p4_cand + 0.35*nli_ratio_prev):.4f}")

    # 5-fold OOF Logistic Validator combining (oof_4src, g9_dom, 10tab_dom, rank, nli_full_rat, nli_full_ent, nli_sum_rat, nli_sum_ent)
    idx_ex = cand_items[:, 0].astype(int)
    idx_col = cand_items[:, 1].astype(int)
    feat = np.column_stack([
        p4_cand,
        sig["oof_g9_dom"][idx_ex, idx_col],
        sig["oof_10tab_dom"][idx_ex, idx_col],
        sig["oof_tab_dom"][idx_ex, idx_col],
        sig["oof_mb_dom"][idx_ex, idx_col],
        nli_ratio_prev,
        nli_ent_prev,
        rat_s,
        ent_s,
    ])
    # Map each train row to its CV fold id
    fold_of_ex = np.zeros(len(train_ex), dtype=int)
    for f, (_, vi) in enumerate(splits):
        fold_of_ex[vi] = f
    cand_fold = fold_of_ex[idx_ex]

    oof_val_base = np.zeros(len(cand_items))
    oof_val_nli = np.zeros(len(cand_items))
    for f in range(5):
        tr_m = cand_fold != f
        va_m = cand_fold == f
        clf0 = LogisticRegression(C=0.3, max_iter=300).fit(feat[tr_m, :5], y_cand[tr_m])
        clf1 = LogisticRegression(C=0.3, max_iter=300).fit(feat[tr_m], y_cand[tr_m])
        oof_val_base[va_m] = clf0.predict_proba(feat[va_m, :5])[:, 1]
        oof_val_nli[va_m] = clf1.predict_proba(feat[va_m])[:, 1]
    print(f"  5-fold OOF Validator AUC (local 5-feats only): {roc_auc_score(y_cand, oof_val_base):.4f}")
    print(f"  5-fold OOF Validator AUC (local + NLI feats):  {roc_auc_score(y_cand, oof_val_nli):.4f}")

    # Check end-to-end 568-OOF J2a effect if we update cand_items probs in oof_4src!
    def eval_oof_j2a(mod_probs):
        tot = []
        for _, vi in splits:
            ti = np.setdiff1d(np.arange(len(train_ex)), vi)
            dec = bundle["dec_2a"].__class__(HARM_DOMAINS, NMH).fit(mod_probs[ti], [true_dom_tr[k] for k in ti])
            for idx, p in zip(vi, dec.predict(mod_probs[vi])):
                sa, sb = set(true_dom_tr[idx]), set(p)
                tot.append(len(sa & sb) / len(sa | sb))
        return float(np.mean(tot))

    base_j = eval_oof_j2a(sig["oof_4src"])
    # Compare replacing candidate 2nd/3rd probs with blend or oof_val_nli
    for w_nli in (0.0, 0.25, 0.45, 0.65):
        mod = sig["oof_4src"].copy()
        for k, (ei, ci, _, _, _) in enumerate(cand_items):
            ei, ci = int(ei), int(ci)
            mod[ei, ci] = (1.0 - w_nli) * mod[ei, ci] + w_nli * oof_val_nli[k]
        print(f"  568 Nested OOF J2a (replace cand w_val={w_nli:.2f}): {eval_oof_j2a(mod):.4f} (base={base_j:.4f})")

    np.savez_compressed(CACHE_DIR / "train_nli_atomic.npz", p_ref_r=p_ref_r, p_ref_s=p_ref_s, p_cand_sum=p_cand_sum, oof_val_nli=oof_val_nli, oof_val_base=oof_val_base)
    print(f"Elapsed: {time.time() - t0:.1f}s")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
