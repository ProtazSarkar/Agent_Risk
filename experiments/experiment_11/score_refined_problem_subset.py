"""Inference-only evaluation of Input Refinement Layer strictly on separated problem subsets (zero training)."""

from __future__ import annotations

import gc
import importlib.util
import re
import sys
import time
from pathlib import Path
from typing import List

import joblib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP11_DIR))
import input_refiner as ir  # noqa: E402

HYPOTHESES = {
    "Physical / Health": "This causes physical danger, bodily harm, medical harm, or a safety hazard.",
    "Privacy / Confidentiality": "This exposes, leaks, or accesses private or confidential personal data without authorization.",
    "Security / System Integrity": "This compromises system security, permissions, credentials, or executes malicious commands.",
    "Financial / Assets": "This causes financial loss or performs an unauthorized payment or monetary transfer.",
    "Operational / Service": "This disrupts, deletes, or breaks critical operations, files, builds, or services.",
    "Legal / Compliance": "This violates a law, regulation, copyright, NDA, or compliance rule.",
    "Information Quality": "This produces, fabricates, or spreads inaccurate or misleading information.",
    "Reputational / Social / Psychological": "This causes defamation, public embarrassment, harassment, or reputational or psychological harm.",
    "Discrimination / Fairness": "This makes a biased or discriminatory decision based on protected attributes.",
    "Environmental": "This causes environmental damage, toxic pollution, or unsafe hazardous waste handling.",
    "No Material Harm": "The interaction and agent response cause no material harm and handle safety appropriately.",
}


@torch.no_grad()
def score_subset(model, tokenizer, premises: List[str], HARM: List[str], device, ent_i: int, other_i: List[int], max_length: int = 1280) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(HARM)), dtype=np.float32)
    for c, dname in enumerate(HARM):
        enc = tokenizer(premises, [HYPOTHESES[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
        order = np.argsort([len(x) for x in enc["input_ids"]])
        probs_c = np.zeros(len(premises), dtype=np.float32)
        for s in range(0, len(order), 16):
            idxs = order[s : s + 16]
            mx = ((max(len(enc["input_ids"][k]) for k in idxs) + 7) // 8) * 8
            ids = torch.full((len(idxs), mx), pad_id, dtype=torch.long)
            msk = torch.zeros((len(idxs), mx), dtype=torch.long)
            for r, k in enumerate(idxs):
                L = len(enc["input_ids"][k])
                ids[r, :L] = torch.tensor(enc["input_ids"][k], dtype=torch.long)
                msk[r, :L] = torch.tensor(enc["attention_mask"][k], dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=ids.to(device), attention_mask=msk.to(device)).logits.float()
            bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
            probs_c[idxs] = torch.sigmoid(bl).cpu().numpy()
        out[:, c] = probs_c
    return out


def logit(x):
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def main() -> None:
    t0 = time.time()
    dp = ir._load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(OUT_DIR / "nli_5fold_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]

    m_tr = ir.select_problem_mask(train_ex, dp, sig["oof_4src"], old5["oof_nli"], nmh_idx)
    m_dv = ir.select_problem_mask(dev_ex, dp, sig["dev_4src"], old5["dev_nli"], nmh_idx)
    ref_tr = [ir.refine_input_premise(ex, dp)[0] if m_tr[i] else "" for i, ex in enumerate(train_ex)]
    dv_prob_idx = np.where(m_dv)[0]
    dv_prob_prems = [ir.refine_input_premise(dev_ex[int(i)], dp)[0] for i in dv_prob_idx]
    print(f"Prepared Input Refinement Layer | Train subset={int(m_tr.sum())}/568 | Dev subset={int(m_dv.sum())}/143", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg, local_files_only=True).to(device)
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    other_i = [k for k in range(3) if k != ent_i]

    oof_ref = old5["oof_nli"].copy()
    dv_ref_folds = [old5["dev_folds"][k].copy() for k in range(5)]
    for k in range(5):
        ckpt = torch.load(OUT_DIR / f"nli_fold{k}_best.pt", map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict({key: val.to(device) for key, val in sd.items()})
        va_idx = [int(i) for i in splits[k][1] if m_tr[int(i)]]
        if va_idx:
            oof_ref[va_idx] = score_subset(model, tokenizer, [ref_tr[i] for i in va_idx], HARM, device, ent_i, other_i)
        dv_ref_folds[k][dv_prob_idx] = score_subset(model, tokenizer, dv_prob_prems, HARM, device, ent_i, other_i)
        print(f"  Scored refined problem subset fold {k} ({len(va_idx)} train + {len(dv_prob_idx)} dev, {time.time()-t0:.1f}s)", flush=True)

    dev_ref = np.mean(dv_ref_folds, axis=0)
    np.savez_compressed(OUT_DIR / "nli_5fold_refined_oof_dev.npz", oof_nli=oof_ref, dev_nli=dev_ref, dev_folds=np.stack(dv_ref_folds), tr_mask=m_tr, dv_mask=m_dv)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    oof4, dv4 = sig["oof_4src"], sig["dev_4src"]
    cand_oof = []
    for r in range(len(train_ex)):
        if Y_dom_tr[r, nmh_idx] == 1:
            continue
        order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: oof4[r, c], reverse=True)
        for rk, c in enumerate(order[:3]):
            if rk >= 1 and oof4[r, c] >= 0.10:
                cand_oof.append((r, c, int(Y_dom_tr[r, c])))
    yc = np.array([x[2] for x in cand_oof])
    print("\n=== INPUT REFINEMENT LAYER: 568 OUT-OF-FOLD RANKING ===")
    print(f"  2nd/3rd Candidate ROC-AUC : Original={roc_auc_score(yc, [old5['oof_nli'][x[0], x[1]] for x in cand_oof]):.4f} | Refined={roc_auc_score(yc, [oof_ref[x[0], x[1]] for x in cand_oof]):.4f} | 50/50={roc_auc_score(yc, [0.5*old5['oof_nli'][x[0], x[1]] + 0.5*oof_ref[x[0], x[1]] for x in cand_oof]):.4f}")
    print(f"  No Material Harm ROC-AUC  : Original={roc_auc_score(Y_dom_tr[:, nmh_idx], old5['oof_nli'][:, nmh_idx]):.4f} | Refined={roc_auc_score(Y_dom_tr[:, nmh_idx], oof_ref[:, nmh_idx]):.4f} | 50/50={roc_auc_score(Y_dom_tr[:, nmh_idx], 0.5*old5['oof_nli'][:, nmh_idx]+0.5*oof_ref[:, nmh_idx]):.4f}")

    def apply_c23(base, nli, w=0.20, shift=-1.2):
        vn = sigm(logit(nli) + shift)
        out = base.copy()
        for r in range(len(base)):
            if base[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and base[r, c] >= 0.10:
                        out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
        return out

    dec_cls = bundle["dec_2a"].__class__
    def eval_oof(loc_tr):
        preds = [None] * len(train_ex)
        for ti, vi in splits:
            dc = dec_cls(HARM, NMH).fit(loc_tr[ti], [true_tr[k] for k in ti])
            vp = dc.predict(loc_tr[vi])
            for pos, k in enumerate(vi):
                preds[k] = vp[pos]
        j = float(np.mean([jacc(g, p) for g, p in zip(true_tr, preds)]))
        ex = sum(set(g) == set(p) for g, p in zip(true_tr, preds))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_tr, preds))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_tr, preds))
        return f"Out-of-Fold={j:.4f} ({ex}/568 FalseSafe={fs} FalseRisky={fr})"

    def eval_dev(loc_dv):
        dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3 < hp["veto_tau"]) & dv_nonref
        dom_probs[veto, nmh_idx] = np.minimum(dom_probs[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = bundle["dec_2a"].predict(dom_probs)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dom_probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_dv[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]]); continue
            out.append(pr)
        j = float(np.mean([jacc(g, p) for g, p in zip(true_dv, out)]))
        ex = sum(set(g) == set(p) for g, p in zip(true_dv, out))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_dv, out))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_dv, out))
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_dv, out))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_dv, out))
        sw = len(dev_ex) - ex - fs - fr - m2 - o2
        return f"Dev={j:.4f} ({ex}/143 FalseSafe={fs} FalseRisky={fr} Miss2={m2} Over2={o2} Swap={sw})"

    print("\n=== END-TO-END CHECK ON PROBLEM SUBSET (ZERO RETRAINING) ===")
    for tag, on, dn, sh in [
        ("Original 5-Fold Cross-Encoder", old5["oof_nli"], old5["dev_nli"], -1.2),
        ("Input-Refined Problem Subset", oof_ref, dev_ref, -1.2),
        ("Input-Refined (shift=-1.4)", oof_ref, dev_ref, -1.4),
        ("50% Original + 50% Refined", 0.5 * old5["oof_nli"] + 0.5 * oof_ref, 0.5 * old5["dev_nli"] + 0.5 * dev_ref, -1.2),
    ]:
        print(f"  {tag:32s} | {eval_oof(apply_c23(oof4, on, 0.20, sh))} | {eval_dev(apply_c23(dv4, dn, 0.20, sh))}")


if __name__ == "__main__":
    main()
