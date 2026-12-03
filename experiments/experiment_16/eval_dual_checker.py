"""Evaluate Experiment 16 Dual-Domain Causal Checker standalone and fused with best_08403 + 5-Fold NLI."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

EXP16_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP16_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
CACHE_PATH = EXP16_DIR / "output" / "causal_dual_cache.jsonl"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP16_DIR))
import causal_dual_checker as cdc  # noqa: E402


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


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_row(label: str, true_sets: List[List[str]], pred_sets: List[List[str]], nmh: str) -> str:
    n = len(true_sets)
    j = float(np.mean([jacc(g, p) for g, p in zip(true_sets, pred_sets)]))
    ex = sum(set(g) == set(p) for g, p in zip(true_sets, pred_sets))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_sets, pred_sets))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_sets, pred_sets))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_sets, pred_sets))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_sets, pred_sets))
    sw = n - ex - fs - fr - m2 - o2
    return f"  {label:42s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d}"


def main() -> None:
    if not CACHE_PATH.exists():
        print(f"No cache found at {CACHE_PATH}. Run run_dual_checker_groq.py first (with GROQ_API_KEY + network).")
        return

    dp = _load_isolated("exp03_dp_16e", EXP03_DIR / "data_prep.py", EXP03_DIR)
    _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    dev_ex = dp.load_dataset_with_manifest("dev")
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    true_dv = [e.risk_domains for e in dev_ex]

    cache_map: Dict[str, dict] = {}
    for ln in open(CACHE_PATH, encoding="utf-8"):
        if ln.strip():
            rec = json.loads(ln)
            cache_map[rec["example_id"]] = rec["causal_output"]

    cov_idx = [i for i, e in enumerate(dev_ex) if e.example_id in cache_map]
    print(f"Loaded {len(cache_map)} cached records ({len(cov_idx)} / 143 Dev rows covered).")
    if not cov_idx:
        return

    causal_dom = sig["dev_gpt_dom"].copy()
    dual_flags = np.zeros(len(dev_ex), dtype=bool)
    for i in cov_idx:
        _, dv, _, meta = cdc.parse_dual_causal_output(cache_map[dev_ex[i].example_id])
        # Map canonical domain indices cleanly to bundle["harm_domains"] order
        for c, dname in enumerate(cdc.HARM_DOMAINS):
            causal_dom[i, HARM.index(dname)] = dv[c]
        dual_flags[i] = bool(meta["dual_domain_triggered"])

    dv4 = sig["dev_4src"]
    vn11 = sigm(logit(e11["dev_nli"]) - 1.2)
    loc = dv4.copy()
    for r in range(len(dev_ex)):
        if dv4[r, nmh_idx] < 0.50:
            for rk, c in enumerate(sorted([k for k in range(len(HARM)) if k != nmh_idx], key=lambda k: dv4[r, k], reverse=True)[:3]):
                if rk >= 1 and dv4[r, c] >= 0.10:
                    loc[r, c] = 0.80 * dv4[r, c] + 0.20 * vn11[r, c]

    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def decode_with(gpt_mat: np.ndarray, use_consensus_guard: bool = True) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc + (hp["w_2a_gpt"] + hp["w_2a_qwn"]) * gpt_mat if use_consensus_guard else gpt_mat
        if use_consensus_guard:
            dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc[veto, nmh_idx])
            # Protect safe items where 3-neural consensus & 4-source strongly agree on NMH
            safe_guard = (mx3 >= 0.80) & (loc[:, nmh_idx] >= 0.80)
            dp_p[safe_guard, nmh_idx] = np.maximum(dp_p[safe_guard, nmh_idx], 0.85)
        raw = bundle["dec_2a"].predict(dp_p)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr and not dual_flags[i]:
                od = sorted([(d, float(dp_p[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]])
                    continue
            out.append(pr)
        return out

    sub_true = [true_dv[i] for i in cov_idx]
    pr_base = decode_with(sig["dev_gpt_dom"] * (hp["w_2a_gpt"] / (hp["w_2a_gpt"] + hp["w_2a_qwn"])) + sig["dev_qwn_dom"] * (hp["w_2a_qwn"] / (hp["w_2a_gpt"] + hp["w_2a_qwn"])), use_consensus_guard=True)
    pr_raw = decode_with(causal_dom, use_consensus_guard=False)
    pr_guard = decode_with(causal_dom, use_consensus_guard=True)

    print("\n=== EVALUATION ON COVERED DEV ROWS ===")
    print(stats_row("Baseline 0.8508 (covered slice)", sub_true, [pr_base[i] for i in cov_idx], NMH))
    print(stats_row("Dual Causal Checker standalone", sub_true, [pr_raw[i] for i in cov_idx], NMH))
    print(stats_row("Dual Checker + Consensus Safe Guard", sub_true, [pr_guard[i] for i in cov_idx], NMH))


if __name__ == "__main__":
    main()
