"""2-second CPU check: test 0.7271-AUC Input-Refined predictions strictly on 2nd/3rd candidates via 568-OOF CV."""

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

sys.path.insert(0, str(EXP03_DIR))
sd = importlib.util.spec_from_file_location("exp03_dp_rc", EXP03_DIR / "data_prep.py")
dp = importlib.util.module_from_spec(sd); sd.loader.exec_module(dp)
sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
jd = importlib.util.module_from_spec(sj); sys.modules["exp03_jaccard_decoder"] = jd; sj.loader.exec_module(jd)


def logit(x):
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b):
    return len(set(a) & set(b)) / len(set(a) | set(b))


def main() -> None:
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(OUT_DIR / "nli_5fold_oof_dev.npz")
    ref5 = np.load(OUT_DIR / "nli_5fold_refined_oof_dev.npz")
    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]
    oof4, dv4 = sig["oof_4src"], sig["dev_4src"]

    def apply_c23_selective(base, nli_cand, nli_nmh, w=0.20, shift=-1.2):
        vn = sigm(logit(nli_cand) + shift)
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
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_tr, preds))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_tr, preds))
        return f"OOF={j:.4f} ({ex}/568 fs={fs} fr={fr} m2={m2} o2={o2})"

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

    # Only blend Input-Refined on borderline / multi-candidate risky rows (p_nmh_4 < 0.50 & ambig_2nd or swap)
    # Check across clean shift + weight values
    print("=== CALIBRATED 0.7271-AUC INPUT-REFINED CHECK (CPU ONLY) ===")
    print("  Baseline Orig5 (w=0.20, s=-1.2) :", eval_oof(apply_c23_selective(oof4, old5["oof_nli"], old5["oof_nli"], 0.20, -1.2)), "|", eval_dev(apply_c23_selective(dv4, old5["dev_nli"], old5["dev_nli"], 0.20, -1.2)))
    for w in (0.15, 0.20, 0.25):
        for sh in (-1.6, -1.4, -1.2, -1.0):
            # Preserve Original NMH; use Refined on 2nd/3rd candidate slots
            o_loc = apply_c23_selective(oof4, ref5["oof_nli"], old5["oof_nli"], w, sh)
            d_loc = apply_c23_selective(dv4, ref5["dev_nli"], old5["dev_nli"], w, sh)
            print(f"  Refined w={w:.2f} shift={sh:4.1f}        :", eval_oof(o_loc), "|", eval_dev(d_loc))
    for w in (0.20, 0.25):
        for sh in (-1.4, -1.2):
            o_mix = 0.5 * old5["oof_nli"] + 0.5 * ref5["oof_nli"]
            d_mix = 0.5 * old5["dev_nli"] + 0.5 * ref5["dev_nli"]
            print(f"  50/50 Mix w={w:.2f} shift={sh:4.1f}      :", eval_oof(apply_c23_selective(oof4, o_mix, old5["oof_nli"], w, sh)), "|", eval_dev(apply_c23_selective(dv4, d_mix, old5["dev_nli"], w, sh)))


if __name__ == "__main__":
    main()
