"""Evaluates Fold-0 Contrastive Refinement impact on Dev (N=143) standalone and inside best_08403 + NLI."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import re
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

EXP12_DIR = Path(__file__).resolve().parent
ROOT = EXP12_DIR.parents[1]
EXP03 = ROOT / "experiments" / "experiment_03"
EXP11 = ROOT / "experiments" / "experiment_11"
BEST = ROOT / "models" / "best_08403"

sys.path.insert(0, str(EXP03))
import data_prep as dp3
import jaccard_decoder as jdec

sys.modules["exp03_jaccard_decoder"] = jdec

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def logit(x):
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    train_ex = dp3.load_dataset_with_manifest("train")
    dev_ex = dp3.load_dataset_with_manifest("dev")
    _, Y_tr, _ = dp3.encode_labels(train_ex)
    y_sev_dv, Y_dv, _ = dp3.encode_labels(dev_ex)
    true_d_tr = [e.risk_domains for e in train_ex]
    true_d_dv = [e.risk_domains for e in dev_ex]
    true_v_dv = [e.risk_drivers for e in dev_ex]

    HARM_DOMAINS = list(dp3.HARM_DOMAINS)
    NMH = "No Material Harm"
    nmh_i = HARM_DOMAINS.index(NMH)

    bundle = joblib.load(BEST / "best_08403_bundle.joblib")
    sig = np.load(BEST / "signals_cache.npz")
    z12 = np.load(EXP12_DIR / "output" / "fold0_refined_oof_dev.npz")
    c03 = np.load(ROOT / "experiments" / "experiment_07" / "output_exp03_gnn" / "exp03_probs_cache.npz")
    hp = bundle["hyperparams"]

    dec_mb = jdec.ExpectedJaccardDecoder(HARM_DOMAINS, NMH).fit(c03["oof_mb_dom"], true_d_tr)
    dec_drv = jdec.ExpectedJaccardDecoder(list(dp3.RISK_DRIVERS), "No Material Risk").fit(c03["oof_mb_drv"], [e.risk_drivers for e in train_ex])

    def rep(lbl, d_p, v_p, s_p):
        pd, pv = dec_mb.predict(d_p), dec_drv.predict(v_p)
        j2a = float(np.mean([jacc(g, p) for g, p in zip(true_d_dv, pd)]))
        j2b = float(np.mean([jacc(g, p) for g, p in zip(true_v_dv, pv)]))
        mae = float(np.mean(np.abs(y_sev_dv - np.clip(np.rint(s_p), 1, 5))))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_d_dv, pd))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_d_dv, pd))
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_d_dv, pd))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_d_dv, pd))
        ex = sum(set(g) == set(p) for g, p in zip(true_d_dv, pd))
        print(f"  {lbl:34s} | MAE={mae:.4f} | J2a={j2a:.4f} ({ex}/143) fs={fs:2d} fr={fr:2d} m2={m2:2d} o2={o2:2d} | J2b={j2b:.4f}")

    print("=== 1. STANDALONE EXP03_MB vs FOLD-0 CONTRASTIVE REFINEMENT ON DEV (N=143) ===")
    rep("Orig exp03_mb (5-fold avg)", c03["dev_mb_dom"], c03["dev_mb_drv"], c03["dev_mb_sev"])
    rep("Refined Fold-0 alone (epoch 2)", z12["ref_dv_dom"], z12["ref_dv_drv"], z12["ref_dv_sev"])
    rep("Blend 0.70*Orig + 0.30*RefFold0", 0.7 * c03["dev_mb_dom"] + 0.3 * z12["ref_dv_dom"],
        0.7 * c03["dev_mb_drv"] + 0.3 * z12["ref_dv_drv"], 0.7 * c03["dev_mb_sev"] + 0.3 * z12["ref_dv_sev"])

    print("\n=== 2. DEV ROC-AUC ON RARE/MISSED DOMAINS: Orig 5-fold exp03_mb vs Refined Fold-0 ===")
    for d in ("No Material Harm", "Security / System Integrity", "Financial / Assets", "Operational / Service",
              "Legal / Compliance", "Information Quality", "Reputational / Social / Psychological", "Discrimination / Fairness"):
        c = HARM_DOMAINS.index(d)
        a0 = roc_auc_score(Y_dv[:, c], c03["dev_mb_dom"][:, c])
        ar = roc_auc_score(Y_dv[:, c], z12["ref_dv_dom"][:, c])
        ab = roc_auc_score(Y_dv[:, c], 0.5 * c03["dev_mb_dom"][:, c] + 0.5 * z12["ref_dv_dom"][:, c])
        print(f"  {d[:34]:34s} (sup={int(Y_dv[:,c].sum()):2d}): orig5={a0:.4f} | refF0={ar:.4f} | 50/50={ab:.4f}")

    # Check inside best_08403 + 3-Fold NLI
    f0_dev = np.load(EXP11 / "output" / "dev_nli_fold0_probs.npz")["dv_nli"]
    f1_dev = np.load(EXP11 / "output" / "fold1_oof_dev.npz")["dev_probs"]
    f2_dev = np.load(EXP11 / "output" / "fold2_oof_dev.npz")["dev_probs"]
    nli_3f = (f0_dev + f1_dev + f2_dev) / 3.0
    vn_e = sigm(logit(nli_3f) - 1.2)

    dv_4 = sig["dev_4src"].copy()
    loc_nli = dv_4.copy()
    for r in range(len(dev_ex)):
        if dv_4[r, nmh_i] < 0.50:
            order = sorted([c for c in range(11) if c != nmh_i], key=lambda c: dv_4[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and dv_4[r, c] >= 0.10:
                    loc_nli[r, c] = 0.80 * dv_4[r, c] + 0.20 * vn_e[r, c]

    def run_full(loc_d, mb_d, ref_flag=False):
        dp = hp["w_2a_loc"] * loc_d + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([mb_d[:, nmh_i], sig["dev_g7_dom"][:, nmh_i], sig["dev_g9_dom"][:, nmh_i]])
        veto = (mx3 < hp["veto_tau"]) & dv_nonref
        if ref_flag:
            veto = veto | ((mb_d[:, nmh_i] < 0.25) & (sig["dev_tab_dom"][:, nmh_i] < 0.35))
        dp[veto, nmh_i] = np.minimum(dp[veto, nmh_i], loc_d[veto, nmh_i])
        raw = bundle["dec_2a"].predict(dp)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                ord_d = sorted([(d, float(dp[i, HARM_DOMAINS.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                s_idx = HARM_DOMAINS.index(ord_d[1][0])
                if max(float(loc_d[i, s_idx]), float(sig["dev_g9_dom"][i, s_idx])) < hp["sec_loc_min"]:
                    out.append([ord_d[0][0]])
                    continue
            out.append(pr)
        return out

    print("\n=== 3. INTEGRATED INSIDE best_08403 + 3-FOLD FT-NLI ON DEV (N=143) ===")
    for name, ld, mbd, rf in [
        ("best_08403 (orig)", dv_4, sig["dev_mb_dom"], False),
        ("+ 3-Fold FT-NLI", loc_nli, sig["dev_mb_dom"], False),
        ("+ 3-Fold NLI + 0.30 RefMB (veto)", loc_nli, 0.7 * sig["dev_mb_dom"] + 0.3 * z12["ref_dv_dom"], False),
        ("+ 3-Fold NLI + RefMB (incl Ref veto)", loc_nli, 0.5 * sig["dev_mb_dom"] + 0.5 * z12["ref_dv_dom"], True),
    ]:
        pr = run_full(ld, mbd, rf)
        j2a = float(np.mean([jacc(g, p) for g, p in zip(true_d_dv, pr)]))
        ex = sum(set(g) == set(p) for g, p in zip(true_d_dv, pr))
        fs = sum((NMH in p) and (NMH not in g) for g, p in zip(true_d_dv, pr))
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_d_dv, pr))
        m2 = sum((NMH not in p) and set(p) < set(g) for g, p in zip(true_d_dv, pr))
        o2 = sum((NMH not in g) and (NMH not in p) and set(g) < set(p) for g, p in zip(true_d_dv, pr))
        print(f"  {name:40s} | J2a={j2a:.4f} ({ex}/143) fs={fs} fr={fr} m2={m2} o2={o2}")


if __name__ == "__main__":
    main()
