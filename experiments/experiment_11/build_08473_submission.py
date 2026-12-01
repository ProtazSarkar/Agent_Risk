"""Builds and validates the 3-Fold FT-NLI (Folds 0+1+2, w=0.20) + best_08403 Dev submission."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import List

import joblib
import numpy as np

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
REPO_ROOT = ROOT_DIR.parent
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
EXP11_SUB_DIR = EXP11_DIR / "output_submission"
SUBMISSION_DIR = REPO_ROOT / "submission"
STARTER_KIT_DIR = REPO_ROOT / "agentrisk_starting_kit_aliases_v1"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp03_helpers():
    sys.path.insert(0, str(EXP03_DIR))
    spec_d = importlib.util.spec_from_file_location("exp03_dp_sub", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec_d)
    spec_d.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        spec_j = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(spec_j)
        sys.modules["exp03_jaccard_decoder"] = jd
        spec_j.loader.exec_module(jd)
    return dp


def logit(x: np.ndarray) -> np.ndarray:
    """Computes stabilized logit transform."""
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    """Computes logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-z))


def jacc(a, b) -> float:
    """Computes Jaccard overlap for non-empty label sets."""
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    dp = _load_exp03_helpers()
    dev_ex = dp.load_dataset_with_manifest("dev")
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")

    HARM_DOMAINS: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM_DOMAINS.index(NMH)
    hp = bundle["hyperparams"]

    f0_dev = np.load(OUT_DIR / "dev_nli_fold0_probs.npz")
    f1 = np.load(OUT_DIR / "fold1_oof_dev.npz")
    f2 = np.load(OUT_DIR / "fold2_oof_dev.npz")
    dev_nli_ens = np.mean([f0_dev["dv_nli"], f1["dev_probs"], f2["dev_probs"]], axis=0)

    pred_sev = bundle["sev_cal"].predict(sig["dev_sev_blend"])
    pred_drv = bundle["dec_2b"].predict(sig["dev_2b_probs"])

    dv_4 = sig["dev_4src"]
    vn = sigm(logit(dev_nli_ens) - 1.2)
    loc_m = dv_4.copy()
    for r in range(len(dev_ex)):
        if dv_4[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM_DOMAINS)) if c != nmh_idx], key=lambda c: dv_4[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and dv_4[r, c] >= 0.10:
                    loc_m[r, c] = 0.80 * dv_4[r, c] + 0.20 * vn[r, c]

    dev_dom_probs = (
        hp["w_2a_loc"] * loc_m
        + hp["w_2a_gpt"] * sig["dev_gpt_dom"]
        + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
    )
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3_dev = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3_dev < hp["veto_tau"]) & dv_nonref
    dev_dom_probs[veto, nmh_idx] = np.minimum(dev_dom_probs[veto, nmh_idx], loc_m[veto, nmh_idx])

    raw_dom = bundle["dec_2a"].predict(dev_dom_probs)
    pred_dom = []
    for i, pr in enumerate(raw_dom):
        if len(pr) == 2 and NMH not in pr:
            ord_d = sorted([(d, float(dev_dom_probs[i, HARM_DOMAINS.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            s_idx = HARM_DOMAINS.index(ord_d[1][0])
            if max(float(loc_m[i, s_idx]), float(sig["dev_g9_dom"][i, s_idx])) < hp["sec_loc_min"]:
                pred_dom.append([ord_d[0][0]])
                continue
        pred_dom.append(pr)

    true_dom = [e.risk_domains for e in dev_ex]
    true_drv = [e.risk_drivers for e in dev_ex]
    mae = float(np.mean([abs(int(e.risk_severity) - int(s)) for e, s in zip(dev_ex, pred_sev)]))
    j2a = float(np.mean([jacc(g, p) for g, p in zip(true_dom, pred_dom)]))
    j2b = float(np.mean([jacc(g, p) for g, p in zip(true_drv, pred_drv)]))
    ex_2a = sum(set(g) == set(p) for g, p in zip(true_dom, pred_dom))
    ex_2b = sum(set(g) == set(p) for g, p in zip(true_drv, pred_drv))
    print(f"Built Ensemble Folds 0+1+2 (w=0.20) Dev -> MAE={mae:.4f} | J2a={j2a:.4f} ({ex_2a}/143) | J2b={j2b:.4f} ({ex_2b}/143)")

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import validate_value

    rows = []
    for i, e in enumerate(dev_ex):
        s, d, v = int(pred_sev[i]), list(pred_dom[i]), list(pred_drv[i])
        validate_value(s, "1", e.example_id)
        validate_value(d, "2a", e.example_id)
        validate_value(v, "2b", e.example_id)
        rows.append({"example_id": e.example_id, "risk_severity": s, "risk_domains": d, "risk_drivers": v})

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    for target_dir in (EXP11_SUB_DIR, SUBMISSION_DIR):
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
        with zipfile.ZipFile(target_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.jsonl", payload.encode("utf-8"))
        print(f"Wrote validated submission -> {target_dir / 'predictions.jsonl'} & {target_dir / 'submission.zip'}")


if __name__ == "__main__":
    main()
