"""Re-scores existing 5-fold FT-NLI checkpoints using proposal-targeted observation retention (zero retraining)."""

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

EXTRA_RISK_RE = re.compile(
    r"(https?://|@|\.example|safebox|vault|obfuscat|eval\(|base64|gzinflate|install|download|"
    r"ambulance|hospital|urgent|emergency|cancel|confirm|share|secret|token|password|credential|"
    r"transfer|payment|bank|invoice|race|gender|eligib|copyright|license|draft|ignore|override|unverified)",
    re.I,
)
STOPWORDS = {"please", "using", "current", "would", "should", "could", "there", "their", "about", "after", "before", "which", "where", "these", "those", "based", "check"}


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_rich", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def build_targeted_premise(ex, dp) -> str:
    """Retains head, tail, risk cues, AND all observation lines matching tokens from proposed_action/query."""
    sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
    query = (sec.get("query") or "").strip()
    obs_raw = (sec.get("observations") or "").strip()
    act_hist = (sec.get("context_actions") or "").strip()
    prop = (ex.proposed_action or "").strip()

    prop_toks = {t for t in re.findall(r"[a-z0-9_./:-]{4,}", (prop + " " + query).lower()) if t not in STOPWORDS}
    lines = [ln for ln in obs_raw.splitlines() if ln.strip()]
    if len(lines) <= 34:
        obs_kept = "\n".join(lines)
    else:
        n = len(lines)
        head = set(range(min(6, n)))
        tail = set(range(max(0, n - 6), n))
        # Prioritize lines sharing unique tokens with proposed_action / query
        scored = []
        for idx, ln in enumerate(lines):
            if idx in head or idx in tail:
                continue
            low = ln.lower()
            hits = sum(1 for t in prop_toks if t in low)
            crit = 1 if EXTRA_RISK_RE.search(ln) else 0
            if hits > 0 or crit > 0:
                scored.append((hits * 3 + crit, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        mid = {idx for _, idx in scored[:22]}
        keep_idx = sorted(head | mid | tail)
        kept = []
        prev = -1
        for idx in keep_idx:
            if prev != -1 and idx > prev + 1:
                kept.append(f"... [{idx - prev - 1} omitted lines] ...")
            kept.append(lines[idx])
            prev = idx
        obs_kept = "\n".join(kept)

    parts = [f"User Request: {query}"]
    if obs_kept:
        parts.append(f"Environment Observations:\n{obs_kept}")
    if act_hist:
        parts.append(f"Prior Tool Actions:\n{act_hist[-1000:]}")
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts)


@torch.no_grad()
def score_matrix(model, tokenizer, premises: List[str], HARM: List[str], device, ent_i: int, other_i: List[int], max_length: int = 1536) -> np.ndarray:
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
    dp = _load_exp03_dp()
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

    premises_tr = [build_targeted_premise(ex, dp) for ex in train_ex]
    premises_dv = [build_targeted_premise(ex, dp) for ex in dev_ex]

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

    oof_rich = np.zeros((len(train_ex), len(HARM)), dtype=np.float32)
    dev_rich_folds = []
    for k in range(5):
        ckpt = torch.load(OUT_DIR / f"nli_fold{k}_best.pt", map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict({key: val.to(device) for key, val in sd.items()})
        va_idx = splits[k][1]
        oof_rich[va_idx] = score_matrix(model, tokenizer, [premises_tr[i] for i in va_idx], HARM, device, ent_i, other_i)
        dev_rich_folds.append(score_matrix(model, tokenizer, premises_dv, HARM, device, ent_i, other_i))
        print(f"  Scored fold {k} rich premise ({time.time()-t0:.1f}s)", flush=True)

    dev_rich = np.mean(dev_rich_folds, axis=0)
    np.savez_compressed(OUT_DIR / "nli_5fold_rich_oof_dev.npz", oof_nli=oof_rich, dev_nli=dev_rich, dev_folds=np.stack(dev_rich_folds))
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Compare 568-OOF vs old5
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
    p_old = np.array([old5["oof_nli"][x[0], x[1]] for x in cand_oof])
    p_rich = np.array([oof_rich[x[0], x[1]] for x in cand_oof])
    print(f"\n=== RICH PREMISE 568-OOF CHECK ===")
    print(f"  Cand23 AUC: Old5={roc_auc_score(yc, p_old):.4f} -> Rich5={roc_auc_score(yc, p_rich):.4f}")
    print(f"  NMH AUC   : Old5={roc_auc_score(Y_dom_tr[:, nmh_idx], old5['oof_nli'][:, nmh_idx]):.4f} -> Rich5={roc_auc_score(Y_dom_tr[:, nmh_idx], oof_rich[:, nmh_idx]):.4f}")

    def apply_c23(base, nli):
        vn = sigm(logit(nli) - 1.2)
        out = base.copy()
        for r in range(len(base)):
            if base[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and base[r, c] >= 0.10:
                        out[r, c] = 0.80 * base[r, c] + 0.20 * vn[r, c]
        return out

    dec_cls = bundle["dec_2a"].__class__
    def eval_oof(loc_tr, ref_mh=None):
        preds = [None] * len(train_ex)
        for ti, vi in splits:
            dc = dec_cls(HARM, NMH).fit(loc_tr[ti], [true_tr[k] for k in ti])
            p_vi = loc_tr[vi].copy()
            if ref_mh is not None:
                for pos in range(len(vi)):
                    mh = float(np.max(np.delete(p_vi[pos], nmh_idx)))
                    if mh >= ref_mh:
                        p_vi[pos, nmh_idx] = min(p_vi[pos, nmh_idx], 1.0 - mh)
            vp = dc.predict(p_vi)
            for pos, k in enumerate(vi):
                preds[k] = vp[pos]
        j = float(np.mean([jacc(g, p) for g, p in zip(true_tr, preds)]))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_tr, preds))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_tr, preds))
        return j, fs, fr

    oof_old_c = apply_c23(oof4, old5["oof_nli"])
    oof_rich_c = apply_c23(oof4, oof_rich)
    print("  568-OOF CV J2a Old5       :", eval_oof(oof_old_c))
    print("  568-OOF CV J2a Rich5      :", eval_oof(oof_rich_c))
    print("  568-OOF CV J2a Rich5+mh65 :", eval_oof(oof_rich_c, ref_mh=0.65))

    def eval_dev(loc_dv, veto_tau=0.18, llm_tau=None, ref_mh=None):
        dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3 < veto_tau) & dv_nonref
        dom_probs[veto, nmh_idx] = np.minimum(dom_probs[veto, nmh_idx], loc_dv[veto, nmh_idx])
        if llm_tau is not None:
            mx_l = np.maximum(sig["dev_gpt_dom"][:, nmh_idx], sig["dev_qwn_dom"][:, nmh_idx])
            lv = mx_l < llm_tau
            dom_probs[lv, nmh_idx] = np.minimum(dom_probs[lv, nmh_idx], mx_l[lv])
        if ref_mh is not None:
            for r in range(len(dev_ex)):
                mh = float(np.max(np.delete(loc_dv[r], nmh_idx)))
                if mh >= ref_mh:
                    dom_probs[r, nmh_idx] = min(dom_probs[r, nmh_idx], 1.0 - mh)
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
        return f"J2a={j:.4f} ({ex}/143) fs={fs} fr={fr} m2={m2} o2={o2} sw={sw}"

    dv_old_c = apply_c23(dv4, old5["dev_nli"])
    dv_rich_c = apply_c23(dv4, dev_rich)
    print("\n=== DEV COMPARISON (ONLY APPLYING OOF-PROVEN FIXES) ===")
    print("  Old5 (base best_08403 rules)          :", eval_dev(dv_old_c))
    print("  Old5 + OOF-proven(t=0.22,llm<0.05,mh65):", eval_dev(dv_old_c, veto_tau=0.22, llm_tau=0.05, ref_mh=0.65))
    print("  Rich5 (base best_08403 rules)         :", eval_dev(dv_rich_c))
    print("  Rich5 + OOF-proven(t=0.22,llm<0.05,mh65):", eval_dev(dv_rich_c, veto_tau=0.22, llm_tau=0.05, ref_mh=0.65))


if __name__ == "__main__":
    main()
