"""Standalone inference & verification from extracted models/best_08403/ bundle (CPU-only)."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import List

import joblib
import numpy as np

BEST_DIR = Path(__file__).resolve().parent
MODELS_DIR = BEST_DIR.parent
ROOT_DIR = MODELS_DIR.parent
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
STARTER_KIT_DIR = ROOT_DIR.parent / "agentrisk_starting_kit_aliases_v1"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp03_helpers():
    sys.path.insert(0, str(EXP03_DIR))
    spec_d = importlib.util.spec_from_file_location("exp03_dp_pred", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec_d)
    spec_d.loader.exec_module(dp)

    if "exp03_jaccard_decoder" not in sys.modules:
        spec_j = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(spec_j)
        sys.modules["exp03_jaccard_decoder"] = jd
        spec_j.loader.exec_module(jd)
    return dp


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify extracted best_08403 bundle")
    parser.add_argument("--out_dir", type=Path, default=BEST_DIR / "output")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dp = _load_exp03_helpers()
    dev_ex = dp.load_dataset_with_manifest("dev")
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")

    HARM_DOMAINS: List[str] = bundle["harm_domains"]
    nmh_idx = HARM_DOMAINS.index("No Material Harm")
    hp = bundle["hyperparams"]

    pred_sev = bundle["sev_cal"].predict(sig["dev_sev_blend"])

    dev_4src = sig["dev_4src"]
    g9_dd = sig["dev_g9_dom"]
    dev_dom_probs = (
        hp["w_2a_loc"] * dev_4src
        + hp["w_2a_gpt"] * sig["dev_gpt_dom"]
        + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
    )
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3_dev = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], g9_dd[:, nmh_idx]])
    veto = (mx3_dev < hp["veto_tau"]) & dv_nonref
    dev_dom_probs[veto, nmh_idx] = np.minimum(dev_dom_probs[veto, nmh_idx], dev_4src[veto, nmh_idx])

    raw_dom = bundle["dec_2a"].predict(dev_dom_probs)
    pred_dom = []
    for i, pr in enumerate(raw_dom):
        if len(pr) == 2 and "No Material Harm" not in pr:
            ordered = sorted([(d, float(dev_dom_probs[i, HARM_DOMAINS.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            sec_idx = HARM_DOMAINS.index(ordered[1][0])
            if max(float(dev_4src[i, sec_idx]), float(g9_dd[i, sec_idx])) < hp["sec_loc_min"]:
                pred_dom.append([ordered[0][0]])
                continue
        pred_dom.append(pr)

    pred_drv = bundle["dec_2b"].predict(sig["dev_2b_probs"])

    n = len(dev_ex)
    mae = sum(abs(int(e.risk_severity) - int(s)) for e, s in zip(dev_ex, pred_sev)) / n
    j2a = sum(len(set(e.risk_domains) & set(d)) / len(set(e.risk_domains) | set(d)) for e, d in zip(dev_ex, pred_dom)) / n
    j2b = sum(len(set(e.risk_drivers) & set(v)) / len(set(e.risk_drivers) | set(v)) for e, v in zip(dev_ex, pred_drv)) / n
    print(f"Verified extracted best_08403 -> MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f}")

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
    (args.out_dir / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
    with zipfile.ZipFile(args.out_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))
    print(f"Saved validated zip -> {args.out_dir / 'submission.zip'}")


if __name__ == "__main__":
    main()
