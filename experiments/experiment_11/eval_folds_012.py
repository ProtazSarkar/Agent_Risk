"""Evaluates Folds 0 + 1 + 2 FT-NLI Ensemble alongside best_08403 across Task 1, Task 2a, and Task 2b."""

from __future__ import annotations

import importlib.util
import json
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
SCRATCH_CACHE = Path(r"C:\Users\prota\.gemini\antigravity\brain\7215ece6-6437-41f3-8b1f-cb12675e1def\scratch\local_simplex_cache.npz")
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_012", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    y_sev_dv, Y_dom_dv, _ = dp.encode_labels(dev_ex)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]
    true_dom_dv = [e.risk_domains for e in dev_ex]
    true_drv_dv = [e.risk_drivers for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    HARM_DOMAINS = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM_DOMAINS.index(NMH)
    hp = bundle["hyperparams"]

    # Load Fold 0, 1, 2 OOF & Dev probs
    f0_oof = np.load(OUT_DIR / "fold0_pilot_probs.npz")
    f0_dev = np.load(OUT_DIR / "dev_nli_fold0_probs.npz")
    f1 = np.load(OUT_DIR / "fold1_oof_dev.npz")
    f2 = np.load(OUT_DIR / "fold2_oof_dev.npz")

    oof_idx = np.concatenate([f0_oof["va_idx"], f1["va_idx"], f2["va_idx"]])
    oof_nli = np.vstack([f0_oof["va_probs"], f1["va_probs"], f2["va_probs"]])
    dev_folds = [f0_dev["dv_nli"], f1["dev_probs"], f2["dev_probs"]]
    dev_nli_ens = np.mean(dev_folds, axis=0)

    # 1. Partial OOF check across Folds 0+1+2 (342/568 unseen scenarios!)
    oof4_sub = sig["oof_4src"][oof_idx]
    y_sub = Y_dom_tr[oof_idx]
    true_sub = [true_dom_tr[k] for k in oof_idx]
    cand_oof = []
    for r in range(len(oof_idx)):
        if y_sub[r, nmh_idx] == 1:
            continue
        order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: oof4_sub[r, c], reverse=True)
        for rk, c in enumerate(order[:3]):
            if rk >= 1 and oof4_sub[r, c] >= 0.10:
                cand_oof.append((r, c, int(y_sub[r, c])))
    yc_o = np.array([x[2] for x in cand_oof])
    p4_o = np.array([oof4_sub[x[0], x[1]] for x in cand_oof])
    pn_o = np.array([oof_nli[x[0], x[1]] for x in cand_oof])
    print(f"=== 1. PARTIAL 3-FOLD OOF CHECK (N={len(oof_idx)}/568 unseen scenarios) ===")
    print(f"  Cand 2nd/3rd AUC (N={len(cand_oof)}, pos={int(yc_o.sum())}): oof4={roc_auc_score(yc_o, p4_o):.4f} | FT-NLI={roc_auc_score(yc_o, pn_o):.4f} | 50/50={roc_auc_score(yc_o, 0.5*p4_o+0.5*pn_o):.4f}")

    # Apply calibrated cand23 (shift=-1.2, w=0.20) on full OOF 0+1+2 subset using full decoder
    vn_oof = sigm(logit(oof_nli) - 1.2)
    mod_oof_sub = oof4_sub.copy()
    for r in range(len(oof_idx)):
        if oof4_sub[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: oof4_sub[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and oof4_sub[r, c] >= 0.10:
                    mod_oof_sub[r, c] = 0.80 * oof4_sub[r, c] + 0.20 * vn_oof[r, c]
    j_o4 = float(np.mean([jacc(g, p) for g, p in zip(true_sub, bundle["dec_2a"].predict(oof4_sub))]))
    j_on = float(np.mean([jacc(g, p) for g, p in zip(true_sub, bundle["dec_2a"].predict(mod_oof_sub))]))
    print(f"  3-Fold OOF J2a (dec_2a): oof4={j_o4:.4f} -> cand23(w=0.20)={j_on:.4f} ({j_on-j_o4:+.4f})")

    # 2. Dev (143) evaluation across Fold 0 vs Fold 1 vs Fold 2 vs 3-Fold Mean!
    pred_sev = bundle["sev_cal"].predict(sig["dev_sev_blend"])
    pred_drv = bundle["dec_2b"].predict(sig["dev_2b_probs"])
    mae = float(np.mean(np.abs(y_sev_dv - pred_sev)))
    j2b = float(np.mean([jacc(g, p) for g, p in zip(true_drv_dv, pred_drv)]))

    def run_2a(loc_dv):
        dev_dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3_dev = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3_dev < hp["veto_tau"]) & dv_nonref
        dev_dom_probs[veto, nmh_idx] = np.minimum(dev_dom_probs[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = bundle["dec_2a"].predict(dev_dom_probs)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                ord_d = sorted([(d, float(dev_dom_probs[i, HARM_DOMAINS.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                s_idx = HARM_DOMAINS.index(ord_d[1][0])
                if max(float(loc_dv[i, s_idx]), float(sig["dev_g9_dom"][i, s_idx])) < hp["sec_loc_min"]:
                    out.append([ord_d[0][0]])
                    continue
            out.append(pr)
        return out

    dv_4 = sig["dev_4src"]
    base_pr = run_2a(dv_4)
    print("\n=== 2. HELD-OUT DEV (N=143) COMPARISON ACROSS FOLDS 0, 1, 2 ===")
    def show(lbl, pr):
        j2a = float(np.mean([jacc(g, p) for g, p in zip(true_dom_dv, pr)]))
        ex = sum(set(g) == set(p) for g, p in zip(true_dom_dv, pr))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_dom_dv, pr))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_dom_dv, pr))
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_dom_dv, pr))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_dom_dv, pr))
        sw = len(dev_ex) - ex - fs - fr - m2 - o2
        print(f"  {lbl:34s} | MAE={mae:.4f} | J2a={j2a:.4f} ({ex}/143) fs={fs} fr={fr} m2={m2} o2={o2} sw={sw} | J2b={j2b:.4f}")

    show("Baseline best_08403", base_pr)
    for tag, dv_nli in [("Fold 0 alone", dev_folds[0]), ("Fold 1 alone", dev_folds[1]), ("Fold 2 alone", dev_folds[2]), ("Ensemble Folds 0+1+2 (w=0.20)", dev_nli_ens)]:
        vn = sigm(logit(dv_nli) - 1.2)
        loc_m = dv_4.copy()
        for r in range(len(dev_ex)):
            if dv_4[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: dv_4[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and dv_4[r, c] >= 0.10:
                        loc_m[r, c] = 0.80 * dv_4[r, c] + 0.20 * vn[r, c]
        show(tag, run_2a(loc_m))

    # Also test blending rare domains too on Folds 0+1+2!
    rare_cols = [HARM_DOMAINS.index(d) for d in ("Legal / Compliance", "Information Quality", "Reputational / Social / Psychological", "Discrimination / Fairness", "Environmental")]
    vn_e = sigm(logit(dev_nli_ens) - 1.2)
    loc_mr = dv_4.copy()
    for r in range(len(dev_ex)):
        if dv_4[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: dv_4[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and dv_4[r, c] >= 0.10:
                    loc_mr[r, c] = 0.80 * dv_4[r, c] + 0.20 * vn_e[r, c]
        for rc in rare_cols:
            loc_mr[r, rc] = 0.70 * loc_mr[r, rc] + 0.30 * vn_e[r, rc]
    show("Ensemble 0+1+2 (+0.30 rare)", run_2a(loc_mr))

    # Print Dev Cand AUC for 3-Fold Ensemble vs baseline
    cand_dv = []
    for i in range(len(dev_ex)):
        if Y_dom_dv[i, nmh_idx] == 1: continue
        order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: dv_4[i, c], reverse=True)
        for rk, c in enumerate(order[:3]):
            if rk >= 1 and dv_4[i, c] >= 0.10: cand_dv.append((i, c, int(Y_dom_dv[i, c])))
    yc_d = np.array([x[2] for x in cand_dv])
    p4_d = np.array([dv_4[x[0], x[1]] for x in cand_dv])
    pn_e = np.array([dev_nli_ens[x[0], x[1]] for x in cand_dv])
    print(f"\nDev Cand 2nd/3rd AUC (N={len(cand_dv)}): dev4={roc_auc_score(yc_d, p4_d):.4f} | 3-Fold FT-NLI={roc_auc_score(yc_d, pn_e):.4f} | 50/50={roc_auc_score(yc_d, 0.5*p4_d+0.5*pn_e):.4f}")


if __name__ == "__main__":
    main()
