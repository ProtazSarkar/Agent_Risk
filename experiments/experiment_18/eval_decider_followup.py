"""Quick calibrated follow-up check for Experiment 18 Decider-MLP + NLI + Hybrid fusion."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

EXP18_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP18_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP18_DIR / "output"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_isolated(mod_name: str, file_path: Path, add_dir: Path | None = None):
    saved_cfg = sys.modules.pop("config", None)
    inserted = False
    if add_dir is not None and str(add_dir) not in sys.path:
        sys.path.insert(0, str(add_dir))
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(mod_name, file_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if inserted and str(add_dir) in sys.path:
            sys.path.remove(str(add_dir))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_line(label: str, gt: List[List[str]], pr: List[List[str]], nmh: str, priv: str, sec: str, fin: str) -> str:
    n = len(gt)
    j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))
    ex = sum(set(g) == set(p) for g, p in zip(gt, pr))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(gt, pr))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(gt, pr))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(gt, pr))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(gt, pr))
    sw = n - ex - fs - fr - m2 - o2
    fp = sum((priv in p) and (priv not in g) for g, p in zip(gt, pr))
    ms = sum((sec in g) and (sec not in p) for g, p in zip(gt, pr))
    mf = sum((fin in g) and (fin not in p) for g, p in zip(gt, pr))
    return f"  {label:46s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FP={fp:2d} MS={ms:2d} MFin={mf:2d}"


def main() -> None:
    dp = _load_isolated("exp03_dp_18f", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_tr, _ = dp.encode_labels(train_ex)
    _, Y_dv, _ = dp.encode_labels(dev_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15 = np.load(EXP15_OUT / "exp15_opt1_5fold_oof_dev.npz")
    e18 = np.load(OUT_DIR / "exp18_decider_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    FIN = "Financial / Assets"
    nmh_idx = HARM.index(NMH)

    def decode_strict_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    oof_b4 = sig["oof_4src"]
    dev_b4 = sig["dev_4src"]
    oof_mlp = e18["full_oof_mlp"]
    dev_mlp = e18["full_dev_mlp"]
    oof_ens = e18["full_oof_ens"]
    dev_ens = e18["full_dev_ens"]
    oof_m50 = 0.50 * oof_b4 + 0.50 * oof_mlp
    dev_m50 = 0.50 * dev_b4 + 0.50 * dev_mlp
    oof_m_no17 = 0.50 * oof_mlp + 0.50 * e18["no17_oof_ens"]
    dev_m_no17 = 0.50 * dev_mlp + 0.50 * e18["no17_dev_ens"]

    print("=== 1. STRICT NESTED 5-FOLD OOF (N=568, PURE LOCAL ZERO-API) ===")
    for lbl, om in [
        ("Base 4-Source (.84 base)", oof_b4),
        ("Decider-MLP (with Exp17)", oof_mlp),
        ("50/50 Base4 + Decider-MLP", oof_m50),
        ("50/50 Decider-MLP(17) + Decider-Ens(no17)", oof_m_no17),
    ]:
        print(stats_line(lbl, true_tr, decode_strict_oof(om), NMH, PRIV, SEC, FIN))

    print("\n=== 2. HELD-OUT DEVELOPMENT (N=143, PURE LOCAL ZERO-API, OOF-FIT DECODER) ===")
    for lbl, om, dm in [
        ("Base 4-Source (OOF decoder)", oof_b4, dev_b4),
        ("Decider-MLP (with Exp17)", oof_mlp, dev_mlp),
        ("Decider-Ens (with Exp17)", oof_ens, dev_ens),
        ("50/50 Base4 + Decider-MLP", oof_m50, dev_m50),
        ("50/50 Decider-MLP(17) + Decider-Ens(no17)", oof_m_no17, dev_m_no17),
    ]:
        dec_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        print(stats_line(lbl, true_dv, dec_f.predict(dm), NMH, PRIV, SEC, FIN))

    print("\n=== 3. DEVELOPMENT PRIVACY / SECURITY / FINANCIAL METRICS ===")
    dec_b4_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_b4, true_tr)
    pr_b4_f = dec_b4_f.predict(dev_b4)
    for lbl, om, dm in [
        ("50/50 Base4 + Decider-MLP", oof_m50, dev_m50),
        ("50/50 Decider-MLP(17) + Decider-Ens(no17)", oof_m_no17, dev_m_no17),
    ]:
        dec_t = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        pr_t = dec_t.predict(dm)
        print(f"  -- {lbl} vs Base 4-Source (OOF decoder) --")
        for d in [PRIV, SEC, FIN, NMH]:
            c = HARM.index(d)
            yt = Y_dv[:, c].astype(int)
            auc_b = roc_auc_score(yt, dev_b4[:, c])
            auc_t = roc_auc_score(yt, dm[:, c])
            _, _, fb, _ = precision_recall_fscore_support(yt, [1 if d in p else 0 for p in pr_b4_f], average="binary", zero_division=0)
            pt, rt, ft, _ = precision_recall_fscore_support(yt, [1 if d in p else 0 for p in pr_t], average="binary", zero_division=0)
            print(f"    {d:28s}: AUC {auc_b:.4f} -> {auc_t:.4f} ({auc_t-auc_b:+.4f}) | F1 {fb:.3f} -> {ft:.3f} (P={pt:.3f}, R={rt:.3f})")

    # 4. Hybrid integration using OOF-matched ExpectedJaccardDecoder vs bundle["dec_2a"]
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def run_hybrid_dev(loc_dv: np.ndarray, dec_obj) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = dec_obj.predict(dp_p)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dp_p[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_dv[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]])
                    continue
            out.append(pr)
        return out

    def logit(x):
        xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        return np.log(xc / (1.0 - xc))
    def sigm(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def apply_cand23(base, nli_mat, shift):
        vn = sigm(logit(nli_mat) + shift)
        out = base.copy()
        for r in range(len(out)):
            if out[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: out[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and out[r, c] >= 0.10:
                        out[r, c] = 0.80 * out[r, c] + 0.20 * vn[r, c]
        return out

    print("\n=== 4. HYBRID PIPELINE (CACHED GROQ+QWEN + DECIDER) ON DEV (N=143) ===")
    print(stats_line("Ref Locked 0.8508 (cand23 + bundle dec)", true_dv, run_hybrid_dev(apply_cand23(dev_b4, e11["dev_nli"], -1.2), bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid: 50/50 Base4+Decider-MLP (bundle dec)", true_dv, run_hybrid_dev(dev_m50, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid: Base4+DecMLP+cand23(Exp11)", true_dv, run_hybrid_dev(apply_cand23(dev_m50, e11["dev_nli"], -1.2), bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid: DecMLP+cand23(50% Exp11+15)", true_dv, run_hybrid_dev(apply_cand23(dev_m50, 0.5 * e11["dev_nli"] + 0.5 * e15["dev_nli"], -1.2), bundle["dec_2a"]), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid: Decider-Ens+Base4 (OOF decoder)", true_dv, run_hybrid_dev(0.5 * dev_b4 + 0.5 * dev_ens, jdec.ExpectedJaccardDecoder(HARM, NMH).fit(0.5 * oof_b4 + 0.5 * oof_ens, true_tr)), NMH, PRIV, SEC, FIN))
    print(stats_line("Hybrid: 50/50 MLP(17)+Ens(no17) (bundle dec)", true_dv, run_hybrid_dev(dev_m_no17, bundle["dec_2a"]), NMH, PRIV, SEC, FIN))


if __name__ == "__main__":
    main()
