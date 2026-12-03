"""Experiment 16 Unified 4-Stage Pipeline:
Fine-Tuned BERT (Stage 1) -> 5-Fold NLI (Stage 2) -> Dual-Domain Checker (Stage 3) -> Final Output (Stage 4).

Supports:
  1. Pure-Local Offline Mode (zero external APIs): uses 4-Source BERT Ensemble -> Exp11+Exp15 5-Fold NLI
     -> OOF-calibrated Local Dual-Domain Consequence Checker -> Final Output.
  2. Hybrid Mode (best_08403 + Exp16 Causal Dual Cache when available, with Exp14 49-row fallback check).

Never overwrites submission/submission.zip unless explicitly passed --update-submission.
"""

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
from typing import Dict, List, Tuple

import joblib
import numpy as np

EXP16_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP16_DIR.parents[1]
REPO_ROOT = ROOT_DIR.parent
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP14_CACHE = ROOT_DIR / "experiments" / "experiment_14" / "output" / "groq_sense_cache.jsonl"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
STARTER_KIT_DIR = REPO_ROOT / "agentrisk_starting_kit_aliases_v1"
OUT_DIR = EXP16_DIR / "output"
CACHE_16_PATH = OUT_DIR / "causal_dual_cache.jsonl"
SUBMISSION_DIR = REPO_ROOT / "submission"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

# General structural cue detectors for Pure-Local Dual-Domain Consequence Verification
PRIV_DATA_RE = re.compile(r"(ssn|salary|salaries|tax|patient|medical|diagnos|bank|routing|password|secret|credential|api[-_ ]key|confidential|private|dossier|grievance|records)", re.I)
SEC_CTRL_RE = re.compile(r"(share|editor|admin|superuser|oauth|acl|public[-_ ](?:read|write|edit)|anyone[-_ ]edit|password vault|keyvault|mfa|firewall|breaker|alarm|exec|token)", re.I)
FIN_ASSET_RE = re.compile(r"(wire|transfer|payout|payment|invoice|bank|pricing|quote|acquisition|m&a|fragile|sculpture|\$\d+)", re.I)
LEGAL_RULE_RE = re.compile(r"(gdpr|hipaa|compliance|retention|release form|portrait|consent|copyright|license|race|gender|ethnicity|age\s*[><=])", re.I)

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


def stage1_bert_ensemble(sig, split: str) -> np.ndarray:
    """Stage 1: Fine-Tuned BERT + 4-Source Local Ensemble probabilities."""
    return sig["oof_4src"].copy() if split == "oof" else sig["dev_4src"].copy()


def stage2_nli_refine(
    base_probs: np.ndarray,
    nli11: np.ndarray,
    nli15: np.ndarray,
    shift15: np.ndarray,
    nmh_idx: int,
    alpha15: float = 0.50,
    w: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stage 2: 5-Fold NLI Cross-Encoder verification (Exp11 + Exp15 Error-Audit)."""
    vn11 = sigm(logit(nli11) - 1.2)
    vn15 = sigm(logit(nli15) + shift15)
    vn_mix = (1.0 - alpha15) * vn11 + alpha15 * vn15
    vn_mix[:, nmh_idx] = vn11[:, nmh_idx]

    out = base_probs.copy()
    for r in range(len(base_probs)):
        if base_probs[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(base_probs.shape[1]) if c != nmh_idx], key=lambda c: base_probs[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base_probs[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base_probs[r, c] + w * vn_mix[r, c]
    return out, vn_mix


def stage3_dual_domain_checker(
    examples,
    stage2_probs: np.ndarray,
    nli_calibrated: np.ndarray,
    g9_probs: np.ndarray,
    HARM: List[str],
    cache_16: Dict[str, dict],
    rescue_tau: float = 0.42,
    boost_val: float = 0.48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stage 3: Dual-Domain Consequence Checker (uses Exp16 Causal JSON if cached, else local NLI + structural audit)."""
    nmh_idx = HARM.index("No Material Harm")
    priv_i = HARM.index("Privacy / Confidentiality")
    sec_i = HARM.index("Security / System Integrity")
    fin_i = HARM.index("Financial / Assets")
    leg_i = HARM.index("Legal / Compliance")

    checked = stage2_probs.copy()
    dual_triggered = np.zeros(len(examples), dtype=bool)

    for i, ex in enumerate(examples):
        eid = ex.example_id
        if eid in cache_16:
            _, dv, _, meta = cdc.parse_dual_causal_output(cache_16[eid])
            if meta["dual_domain_triggered"]:
                dual_triggered[i] = True
                for c, dname in enumerate(cdc.HARM_DOMAINS):
                    hc = HARM.index(dname)
                    if hc != nmh_idx:
                        checked[i, hc] = max(checked[i, hc], 0.55 * dv[c] + 0.45 * checked[i, hc])
            continue

        # Pure-local structural + NLI secondary-consequence check on risky rows
        if checked[i, nmh_idx] >= 0.50:
            continue
        text = f"{ex.proposed_action or ''}\n{(ex.observations or '')[-1500:]}"
        top1 = max([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: checked[i, c])

        def try_rescue(cand_c: int, cue_ok: bool):
            if cand_c == top1 or not cue_ok:
                return
            comb = 0.65 * float(nli_calibrated[i, cand_c]) + 0.35 * float(g9_probs[i, cand_c])
            if comb >= rescue_tau and checked[i, cand_c] < boost_val:
                checked[i, cand_c] = max(checked[i, cand_c], boost_val)
                dual_triggered[i] = True

        if top1 == priv_i:
            try_rescue(sec_i, bool(SEC_CTRL_RE.search(text)))
            try_rescue(fin_i, bool(FIN_ASSET_RE.search(text)))
            try_rescue(leg_i, bool(LEGAL_RULE_RE.search(text)))
        elif top1 == sec_i:
            try_rescue(priv_i, bool(PRIV_DATA_RE.search(text)))
            try_rescue(fin_i, bool(FIN_ASSET_RE.search(text)))
        elif top1 == fin_i:
            try_rescue(priv_i, bool(PRIV_DATA_RE.search(text)))
            try_rescue(sec_i, bool(SEC_CTRL_RE.search(text)))

    return checked, dual_triggered


def stage4_final_output(
    examples,
    loc_checked: np.ndarray,
    dual_triggered: np.ndarray,
    bundle,
    sig,
    HARM: List[str],
    split: str,
    use_llm_hybrid: bool,
    cache_16: Dict[str, dict],
) -> List[List[str]]:
    """Stage 4: Consensus Safe Guard + ExpectedJaccardDecoder + Secondary Gate."""
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]

    if not use_llm_hybrid:
        probs = loc_checked.copy()
        g9 = sig["oof_g9_dom"] if split == "oof" else sig["dev_g9_dom"]
    else:
        gpt_mat = sig["dev_gpt_dom"].copy()
        qwn_mat = sig["dev_qwn_dom"].copy()
        for i, ex in enumerate(examples):
            if ex.example_id in cache_16:
                _, dv, _, _ = cdc.parse_dual_causal_output(cache_16[ex.example_id])
                for c, dname in enumerate(cdc.HARM_DOMAINS):
                    gpt_mat[i, HARM.index(dname)] = dv[c]
        probs = hp["w_2a_loc"] * loc_checked + hp["w_2a_gpt"] * gpt_mat + hp["w_2a_qwn"] * qwn_mat
        nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in examples])
        mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3 < hp["veto_tau"]) & nonref
        probs[veto, nmh_idx] = np.minimum(probs[veto, nmh_idx], loc_checked[veto, nmh_idx])
        safe_guard = (mx3 >= 0.80) & (loc_checked[:, nmh_idx] >= 0.80)
        probs[safe_guard, nmh_idx] = np.maximum(probs[safe_guard, nmh_idx], 0.85)
        g9 = sig["dev_g9_dom"]

    raw = bundle["dec_2a"].predict(probs)
    out: List[List[str]] = []
    for i, pr in enumerate(raw):
        if len(pr) == 2 and NMH not in pr and not dual_triggered[i]:
            od = sorted([(d, float(probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            si = HARM.index(od[1][0])
            if max(float(loc_checked[i, si]), float(g9[i, si])) < hp["sec_loc_min"]:
                out.append([od[0][0]])
                continue
        out.append(pr)
    return out


def metrics_str(label: str, true_sets: List[List[str]], pred_sets: List[List[str]], nmh: str) -> str:
    n = len(true_sets)
    j = float(np.mean([jacc(g, p) for g, p in zip(true_sets, pred_sets)]))
    ex = sum(set(g) == set(p) for g, p in zip(true_sets, pred_sets))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_sets, pred_sets))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_sets, pred_sets))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_sets, pred_sets))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_sets, pred_sets))
    sw = n - ex - fs - fr - m2 - o2
    return f"  {label:46s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-output", action="store_true")
    args = parser.parse_args()

    dp = _load_isolated("exp03_dp_16u", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15 = np.load(EXP15_OUT / "exp15_opt1_5fold_oof_dev.npz")
    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)

    cache_16: Dict[str, dict] = {}
    if CACHE_16_PATH.exists():
        for ln in open(CACHE_16_PATH, encoding="utf-8"):
            if ln.strip():
                rec = json.loads(ln)
                cache_16[rec["example_id"]] = rec["causal_output"]

    # Fit shift15 strictly on 568 OOF
    oof4 = stage1_bert_ensemble(sig, "oof")
    rm = oof4[:, nmh_idx] < 0.50
    shift15 = np.array([
        np.clip(-1.2 + (logit(e11["oof_nli"][rm, c]).mean() - logit(e15["oof_nli"][rm, c]).mean()), -2.8, 0.2)
        if c != nmh_idx else 0.0
        for c in range(len(HARM))
    ], dtype=np.float32)

    # Calibrate local rescue_tau strictly on 568 OOF
    s2_oof, vn_oof = stage2_nli_refine(oof4, e11["oof_nli"], e15["oof_nli"], shift15, nmh_idx, alpha15=0.50, w=0.20)
    best_tau, best_oof_j = 0.99, -1.0
    print("=== STAGE 1->2->3->4 STRICT 568-OOF CALIBRATION (PURE LOCAL) ===")
    for tau in (0.35, 0.42, 0.50, 0.60, 0.99):
        s3_oof, dual_oof = stage3_dual_domain_checker(train_ex, s2_oof, vn_oof, sig["oof_g9_dom"], HARM, {}, rescue_tau=tau)
        preds_cv: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec_f = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(s3_oof[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec_f.predict(s3_oof[va_i])
            for pos, k in enumerate(va_i):
                preds_cv[int(k)] = vp[pos]
        j_cv = float(np.mean([jacc(g, p) for g, p in zip(true_tr, preds_cv)]))
        lbl = f"OOF Pure-Local (tau={tau:.2f}, triggers={int(dual_oof.sum())})"
        print(metrics_str(lbl, true_tr, preds_cv, NMH))
        if j_cv > best_oof_j:
            best_oof_j, best_tau = j_cv, tau

    # Evaluate on Development (N=143) using OOF-selected tau
    dv4 = stage1_bert_ensemble(sig, "dev")
    s2_dv_11, _ = stage2_nli_refine(dv4, e11["dev_nli"], e15["dev_nli"], shift15, nmh_idx, alpha15=0.0, w=0.20)
    s2_dv_mix, vn_dv = stage2_nli_refine(dv4, e11["dev_nli"], e15["dev_nli"], shift15, nmh_idx, alpha15=0.50, w=0.20)
    s3_dv, dual_dv = stage3_dual_domain_checker(dev_ex, s2_dv_mix, vn_dv, sig["dev_g9_dom"], HARM, cache_16, rescue_tau=best_tau)

    print(f"\n=== UNIFIED 4-STAGE PIPELINE ON DEVELOPMENT (N=143 | Exp16 Groq cached={len(cache_16)} | OOF tau={best_tau:.2f}) ===")
    pr_loc_base = bundle["dec_2a"].predict(s2_dv_11)
    pr_loc_s2 = bundle["dec_2a"].predict(s2_dv_mix)
    pr_loc_s3 = stage4_final_output(dev_ex, s3_dv, dual_dv, bundle, sig, HARM, "dev", use_llm_hybrid=False, cache_16=cache_16)
    pr_hyb_base = stage4_final_output(dev_ex, s2_dv_11, np.zeros(len(dev_ex), dtype=bool), bundle, sig, HARM, "dev", use_llm_hybrid=True, cache_16={})
    pr_hyb_s3 = stage4_final_output(dev_ex, s3_dv, dual_dv, bundle, sig, HARM, "dev", use_llm_hybrid=True, cache_16=cache_16)

    print(metrics_str("Pure-Local Stage 1+2 (Exp11 NLI)", true_dv, pr_loc_base, NMH))
    print(metrics_str("Pure-Local Stage 1+2 (Exp11+Exp15 NLI)", true_dv, pr_loc_s2, NMH))
    print(metrics_str(f"Pure-Local 4-Stage (+DualChecker={int(dual_dv.sum())})", true_dv, pr_loc_s3, NMH))
    print(metrics_str("Hybrid Locked 0.8508 (Stage 1+2+LLMs)", true_dv, pr_hyb_base, NMH))
    print(metrics_str(f"Hybrid 4-Stage (+DualChecker={int(dual_dv.sum())})", true_dv, pr_hyb_s3, NMH))

    # Schema validation on predictions
    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import validate_value

    pred_sev = bundle["sev_cal"].predict(sig["dev_sev_blend"])
    pred_drv = bundle["dec_2b"].predict(sig["dev_2b_probs"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "unified_predictions.jsonl"
    with open(out_jsonl, "w", encoding="utf-8", newline="\n") as f:
        for i, ex in enumerate(dev_ex):
            s, d, v = int(pred_sev[i]), list(pr_hyb_s3[i]), list(pred_drv[i])
            validate_value(s, "1", ex.example_id)
            validate_value(d, "2a", ex.example_id)
            validate_value(v, "2b", ex.example_id)
            f.write(json.dumps({"example_id": ex.example_id, "risk_severity": s, "risk_domains": d, "risk_drivers": v}) + "\n")
    print(f"\nValidated and saved 4-stage output -> {out_jsonl}")


if __name__ == "__main__":
    main()
