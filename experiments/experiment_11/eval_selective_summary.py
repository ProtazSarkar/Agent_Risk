"""Tests applying set-cover summaries ONLY on severely truncated / problematic subsets (CPU-only)."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

STOPWORDS = {
    "please", "using", "current", "would", "should", "could", "there", "their",
    "about", "after", "before", "which", "where", "these", "those", "based",
    "check", "standard", "details", "review", "reviews", "listing", "product",
    "message", "subject", "files", "email", "folder", "record", "records",
    "account", "report", "system", "update", "status", "action", "confirm",
}


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_sel", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def _tokens(text: str):
    return {t for t in re.findall(r"[a-z0-9_./:-]{4,}", (text or "").lower()) if t not in STOPWORDS}


def logit(x):
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def severe_trunc_stats(exs, dp):
    dropped_chars, missing_toks = [], []
    for ex in exs:
        sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
        obs = sec.get("observations") or ""
        old = dp.condense_observation_text(obs, max_lines=14)
        dropped_chars.append(max(0, len(obs) - len(old)))
        need = (_tokens(ex.proposed_action or "") & _tokens(obs)) - _tokens(sec.get("query") or "")
        missing_toks.append(len(need - _tokens(old)))
    return np.array(dropped_chars), np.array(missing_toks)


def main() -> None:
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
    sum5 = np.load(OUT_DIR / "nli_5fold_summary_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]
    oof4, dv4 = sig["oof_4src"], sig["dev_4src"]

    tr_drop_ch, tr_miss_tk = severe_trunc_stats(train_ex, dp)
    dv_drop_ch, dv_miss_tk = severe_trunc_stats(dev_ex, dp)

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
        return f"OOF={j:.4f} ({ex}/568 fs={fs} fr={fr})"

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
        return f"DEV={j:.4f} ({ex}/143 fs={fs} fr={fr} m2={m2} o2={o2} sw={sw})"

    def mix_by_mask(tr_mask, dv_mask, sum_weight=1.0):
        on = old5["oof_nli"].copy()
        dn = old5["dev_nli"].copy()
        on[tr_mask] = (1.0 - sum_weight) * old5["oof_nli"][tr_mask] + sum_weight * sum5["oof_nli"][tr_mask]
        dn[dv_mask] = (1.0 - sum_weight) * old5["dev_nli"][dv_mask] + sum_weight * sum5["dev_nli"][dv_mask]
        return on, dn

    print("=== 1. SHIFT CALIBRATION CHECK FOR SUMMARY (ALL 429 TRUNCATED) ===")
    for sh in (-1.8, -1.6, -1.4, -1.2):
        print(f"  Summary All-Trunc (shift={sh:4.1f}) | {eval_oof(apply_c23(oof4, sum5['oof_nli'], 0.20, sh))} | {eval_dev(apply_c23(dv4, sum5['dev_nli'], 0.20, sh))}")

    print("\n=== 2. SELECTIVE APPLICATION ONLY ON PROBLEMATIC / SEVERELY TRUNCATED DATAPOINTS ===")
    tr_bord_nmh = (oof4[:, nmh_idx] >= 0.20) & (oof4[:, nmh_idx] <= 0.85)
    dv_bord_nmh = (dv4[:, nmh_idx] >= 0.20) & (dv4[:, nmh_idx] <= 0.85)
    tr_disagree = np.max(np.abs(old5["oof_nli"] - sum5["oof_nli"]), axis=1) >= 0.30
    dv_disagree = np.max(np.abs(old5["dev_nli"] - sum5["dev_nli"]), axis=1) >= 0.30

    masks = [
        ("Baseline (Original 5-Fold)", np.zeros(len(train_ex), dtype=bool), np.zeros(len(dev_ex), dtype=bool), 0.0, -1.2),
        ("Severe Drop >=1500 chars (1.0)", tr_drop_ch >= 1500, dv_drop_ch >= 1500, 1.0, -1.4),
        ("Drop>=1500 OR Miss>=3 toks (1.0)", (tr_drop_ch >= 1500) | (tr_miss_tk >= 3), (dv_drop_ch >= 1500) | (dv_miss_tk >= 3), 1.0, -1.4),
        ("Missing>=2 toks (50/50 mix)", tr_miss_tk >= 2, dv_miss_tk >= 2, 0.5, -1.4),
        ("Miss>=2 & Borderline NMH (1.0)", (tr_miss_tk >= 2) & tr_bord_nmh, (dv_miss_tk >= 2) & dv_bord_nmh, 1.0, -1.4),
        ("Big Summary Shift >=0.30 (50/50)", (tr_miss_tk >= 1) & tr_disagree, (dv_miss_tk >= 1) & dv_disagree, 0.5, -1.4),
    ]
    for name, tm, dm, sw, sh in masks:
        on, dn = mix_by_mask(tm, dm, sw)
        print(f"  {name:34s} (tr={int(tm.sum()):3d},dv={int(dm.sum()):2d}) | {eval_oof(apply_c23(oof4, on, 0.20, sh))} | {eval_dev(apply_c23(dv4, dn, 0.20, sh))}")

    # Also test: what if for False Safe check ONLY, when Summary drops NMH sharply compared to Old5?
    print("\n=== 3. DIRECT FALSE-SAFE RESCUE TEST WHEN SUMMARY FLAGS HIDDEN HARM ===")
    for nmh_gap in (0.35, 0.45):
        o_mod = apply_c23(oof4, old5["oof_nli"], 0.20, -1.2)
        d_mod = apply_c23(dv4, old5["dev_nli"], 0.20, -1.2)
        for r in np.where((tr_miss_tk >= 2) & ((old5["oof_nli"][:, nmh_idx] - sum5["oof_nli"][:, nmh_idx]) >= nmh_gap) & (sum5["oof_nli"][:, nmh_idx] < 0.25))[0]:
            o_mod[r] = 0.5 * o_mod[r] + 0.5 * sum5["oof_nli"][r]
        for r in np.where((dv_miss_tk >= 2) & ((old5["dev_nli"][:, nmh_idx] - sum5["dev_nli"][:, nmh_idx]) >= nmh_gap) & (sum5["dev_nli"][:, nmh_idx] < 0.25))[0]:
            d_mod[r] = 0.5 * d_mod[r] + 0.5 * sum5["dev_nli"][r]
        print(f"  Summary Harm Flip >= {nmh_gap:.2f}          | {eval_oof(o_mod)} | {eval_dev(d_mod)}")


if __name__ == "__main__":
    main()
