"""Evaluate COMPLETE Experiment 15 Pipelines across all 143 Development examples (Zero external APIs required)."""

from __future__ import annotations

import gc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

EXP15_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP15_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_DIR = ROOT_DIR / "experiments" / "experiment_07"
EXP11_DIR = ROOT_DIR / "experiments" / "experiment_11"
EXP11_OUT = EXP11_DIR / "output"
EXP14_DIR = ROOT_DIR / "experiments" / "experiment_14"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP15_DIR / "output"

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


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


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
    t0 = time.time()
    dp = _load_isolated("exp03_dp_15c", EXP03_DIR / "data_prep.py", EXP03_DIR)
    _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    nm = _load_isolated("exp03_nm_15c", EXP03_DIR / "neural_models.py", EXP03_DIR)
    cfg3 = _load_isolated("exp03_cfg_15c", EXP03_DIR / "config.py", EXP03_DIR)
    s5 = _load_isolated("exp11_s5_15c", EXP11_DIR / "score_summary_5fold.py", EXP11_DIR)
    e14 = _load_isolated("exp14_ev_15c", EXP14_DIR / "eval_exp14_pipeline.py", EXP14_DIR)
    lsr_mod = _load_isolated("exp15_lsr_15c", EXP15_DIR / "local_sense_refiner.py", EXP15_DIR)
    t15 = _load_isolated("exp15_t1_15c", EXP15_DIR / "train_option1_pairwise_nli.py", EXP15_DIR)

    dev_ex = dp.load_dataset_with_manifest("dev")
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15_f0 = np.load(OUT_DIR / "exp15_opt1_fold0_oof_dev.npz")
    with np.load(EXP07_DIR / "dev_gnn_probs.npz") as g7d:
        g7_rsk_dv = g7d["dev_rsk"].astype(np.float32)

    HARM: List[str] = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = OUT_DIR / "exp15_local_sense_dev143.npz"
    if cache_npz.exists():
        z = np.load(cache_npz)
        nli11_ls = z["nli11_ls"]
        nli15_ls = z["nli15_ls"]
        mb_ls = z["mb_ls"]
        dv4_ls = z["dv4_ls"]
        print(f"Loaded cached LocalSense 143 scores from {cache_npz}")
    else:
        print("1. Running Pure-Local MiniLM Sense Refiner on ALL 143 Development scenarios...", flush=True)
        refiner = lsr_mod.LocalSenseRefiner(device="cpu")
        nli_prems_143: List[str] = []
        sense_examples_143 = []
        with open(OUT_DIR / "dev143_local_sense.jsonl", "w", encoding="utf-8", newline="\n") as jf:
            for ex in dev_ex:
                sec = dp.extract_disentangled_sections(ex.formatted_interaction or "")
                g_out = refiner.refine_example(ex, dp)
                row = {"query": sec.get("query", ""), "proposed_action": ex.proposed_action or ""}
                nli_prems_143.append(e14.build_sense_nli_premise(row, g_out))
                s_fmt = e14.build_sense_interaction(row, g_out)
                s_sec = dp.extract_disentangled_sections(s_fmt)
                sense_examples_143.append(
                    dp.AgentRiskExample(
                        example_id=ex.example_id,
                        split="dev",
                        scenario_group=ex.scenario_group,
                        formatted_interaction=s_fmt,
                        proposed_action=ex.proposed_action,
                        risk_severity=ex.risk_severity,
                        risk_domains=ex.risk_domains,
                        risk_drivers=ex.risk_drivers,
                        query=s_sec["query"],
                        thought=s_sec["thought"],
                        context_actions=s_sec["context_actions"],
                        observations=s_sec["observations"],
                    )
                )
                jf.write(json.dumps({"example_id": ex.example_id, "local_sense": g_out}, ensure_ascii=False) + "\n")
        del refiner
        gc.collect()
        print(f"   LocalSense finished 143 rows in {time.time()-t0:.1f}s", flush=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg_nli = AutoConfig.from_pretrained(s5.NLI_MODEL_NAME, local_files_only=True)
        if hasattr(cfg_nli, "reference_compile"):
            cfg_nli.reference_compile = False
        if hasattr(cfg_nli, "use_cache"):
            cfg_nli.use_cache = False
        tok_nli = AutoTokenizer.from_pretrained(s5.NLI_MODEL_NAME, local_files_only=True)
        mod_nli = AutoModelForSequenceClassification.from_pretrained(s5.NLI_MODEL_NAME, config=cfg_nli, local_files_only=True).to(device)
        id2l = {int(k): v.lower() for k, v in mod_nli.config.id2label.items()}
        ent_i = [k for k, v in id2l.items() if "entail" in v][0]
        other_i = [k for k in range(3) if k != ent_i]

        print("2. Scoring 143 LocalSense premises on Experiment 11 5-Fold NLI...", flush=True)
        f_preds = []
        for k in range(5):
            ck = torch.load(EXP11_OUT / f"nli_fold{k}_best.pt", map_location="cpu", weights_only=False)
            sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
            mod_nli.load_state_dict({key: val.to(device) for key, val in sd.items()})
            f_preds.append(s5.score_subset(mod_nli, tok_nli, nli_prems_143, HARM, device, ent_i, other_i, max_length=960))
        nli11_ls = np.mean(f_preds, axis=0).astype(np.float32)

        print("3. Scoring 143 LocalSense premises on Experiment 15 Fold 0 Error-Audit NLI...", flush=True)
        ck15 = torch.load(OUT_DIR / "exp15_opt1_fold0_best.pt", map_location="cpu", weights_only=False)
        mod_nli.load_state_dict({key: val.to(device) for key, val in ck15["state_dict"].items()})
        nli15_ls = t15.score_10_domains(mod_nli, tok_nli, nli_prems_143, HARM, nmh_idx, device, ent_i, other_i, max_length=960)
        nli15_ls[:, nmh_idx] = nli11_ls[:, nmh_idx]

        del mod_nli
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("4. Scoring 143 LocalSense interactions on Experiment 03 5-Fold ModernBERT...", flush=True)
        hw = cfg3.detect_hardware_profile()
        mb_ckpts = [EXP03_DIR / "models" / f"neural_modernbert_fold{k}.pt" for k in range(5)]
        mb_out = nm.infer_neural_checkpoints(mb_ckpts, sense_examples_143, hw)
        mb_ls = mb_out["domain_probs"]
        dv4_ls = e14.recompute_4src_subset(list(range(len(dev_ex))), mb_ls, sig, g7_rsk_dv, bundle["lr_models_2a"], HARM)

        np.savez_compressed(cache_npz, nli11_ls=nli11_ls, nli15_ls=nli15_ls, mb_ls=mb_ls, dv4_ls=dv4_ls)
        print(f"Saved {cache_npz} ({time.time()-t0:.1f}s total)", flush=True)

    # Strict Fold-0 Out-of-Fold Quantile/Mean-Logit calibration for Exp15 (so threshold matches Exp11 cleanly)
    oof_raw11 = e11["oof_nli"][e15_f0["va_idx"]]
    oof_raw15 = e15_f0["va_probs"]
    va_risk_mask = oof_raw11[:, nmh_idx] < 0.50
    shift_match = np.zeros(len(HARM), dtype=np.float32)
    for c in range(len(HARM)):
        if c == nmh_idx:
            continue
        m11 = float(np.mean(logit(oof_raw11[va_risk_mask, c])))
        m15 = float(np.mean(logit(oof_raw15[va_risk_mask, c])))
        shift_match[c] = float(np.clip(-1.2 + (m11 - m15), -2.8, 0.2))

    def apply_cand23_vec(base: np.ndarray, nli: np.ndarray, shift_vec, w: float = 0.20) -> np.ndarray:
        vn = sigm(logit(nli) + shift_vec)
        out = base.copy()
        for r in range(len(base)):
            if base[r, nmh_idx] < 0.50:
                order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and base[r, c] >= 0.10:
                        out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
        return out

    dv4 = sig["dev_4src"]
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3_orig = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto_orig = (mx3_orig < hp["veto_tau"]) & dv_nonref
    mx3_ls = np.maximum.reduce([mb_ls[:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto_ls = (mx3_ls < hp["veto_tau"]) & dv_nonref

    def run_dev(loc_dv: np.ndarray, veto_mask) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dp_p[veto_mask, nmh_idx] = np.minimum(dp_p[veto_mask, nmh_idx], loc_dv[veto_mask, nmh_idx])
        raw = bundle["dec_2a"].predict(dp_p)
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

    print("\n=== PART A: 100% PURE-LOCAL PIPELINE (ZERO GROQ/QWEN API, N=143 DEV) ===")
    print(metrics_str("A0. Local 4-Source baseline", true_dv, bundle["dec_2a"].predict(dv4), NMH))
    print(metrics_str("A1. + Exp11 5-Fold Raw (cand23)", true_dv, bundle["dec_2a"].predict(e14.apply_cand23(dv4, e11["dev_nli"], nmh_idx)), NMH))
    print(metrics_str("A2. + Exp11 5-Fold LocalSense (cand23)", true_dv, bundle["dec_2a"].predict(e14.apply_cand23(dv4, nli11_ls, nmh_idx)), NMH))
    print(metrics_str("A3. + Exp11 5-Fold 50/50 Raw+LocalSense", true_dv, bundle["dec_2a"].predict(e14.apply_cand23(dv4, 0.5 * e11["dev_nli"] + 0.5 * nli11_ls, nmh_idx)), NMH))
    print(metrics_str("A4. + Exp15 Fold0 Calibrated Raw (cand23)", true_dv, bundle["dec_2a"].predict(apply_cand23_vec(dv4, e15_f0["dev_probs"], shift_match)), NMH))
    print(metrics_str("A5. + Exp15 Fold0 LocalSense Calib (cand23)", true_dv, bundle["dec_2a"].predict(apply_cand23_vec(dv4, nli15_ls, shift_match)), NMH))
    loc_ls_50 = 0.5 * dv4 + 0.5 * dv4_ls
    print(metrics_str("A6. 50/50 Local4+LocalSenseMB + Exp11_LS", true_dv, bundle["dec_2a"].predict(e14.apply_cand23(loc_ls_50, nli11_ls, nmh_idx)), NMH))
    print(metrics_str("A7. Pure LocalSenseMB + Exp15_LS Calib", true_dv, bundle["dec_2a"].predict(apply_cand23_vec(dv4_ls, nli15_ls, shift_match)), NMH))

    print("\n=== PART B: FULL PIPELINE WITH BEST_08403 (GROQ+QWEN + LOCAL N=143 DEV) ===")
    base_loc = e14.apply_cand23(dv4, e11["dev_nli"], nmh_idx)
    pred_08508 = run_dev(base_loc, veto_orig)
    print(metrics_str("B0. best_08403 (no NLI)", true_dv, run_dev(dv4, veto_orig), NMH))
    print(metrics_str("B1. Baseline 0.8508 (Exp11 5F Raw)", true_dv, pred_08508, NMH))
    print(metrics_str("B2. 0.8508 + Exp11 LocalSense (cand23)", true_dv, run_dev(e14.apply_cand23(dv4, nli11_ls, nmh_idx), veto_orig), NMH))
    print(metrics_str("B3. 0.8508 + Exp11 50/50 Raw+LS (cand23)", true_dv, run_dev(e14.apply_cand23(dv4, 0.5 * e11["dev_nli"] + 0.5 * nli11_ls, nmh_idx), veto_orig), NMH))
    print(metrics_str("B4. + Exp15 Fold0 Calibrated Raw (cand23)", true_dv, run_dev(apply_cand23_vec(dv4, e15_f0["dev_probs"], shift_match), veto_orig), NMH))
    print(metrics_str("B5. + Exp15+Exp11 50/50 Calib Raw (cand23)", true_dv, run_dev(apply_cand23_vec(dv4, 0.5 * e11["dev_nli"] + 0.5 * e15_f0["dev_probs"], 0.5 * (-1.2 + shift_match)), veto_orig), NMH))
    print(metrics_str("B6. LocalSense MB(50%) + Exp11 LS (cand23)", true_dv, run_dev(e14.apply_cand23(loc_ls_50, 0.5 * e11["dev_nli"] + 0.5 * nli11_ls, nmh_idx), veto_orig), NMH))
    print(metrics_str("B7. LocalSense Full(100%) + Exp15 LS", true_dv, run_dev(apply_cand23_vec(dv4_ls, nli15_ls, shift_match), veto_ls), NMH))


if __name__ == "__main__":
    main()
