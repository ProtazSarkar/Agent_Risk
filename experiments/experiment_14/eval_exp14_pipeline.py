"""Evaluates Experiment 14 Groq Sense-Refined text & unbiased scores on the 49 separated Dev rows (29 misses + 20 controls)."""

from __future__ import annotations

import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

EXP14_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP14_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP04_DIR = ROOT_DIR / "experiments" / "experiment_04"
EXP07_DIR = ROOT_DIR / "experiments" / "experiment_07"
EXP11_DIR = ROOT_DIR / "experiments" / "experiment_11"
EXP11_OUT = EXP11_DIR / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP14_DIR / "output"
TARGET_PATH = OUT_DIR / "target_49_rows.jsonl"
CACHE_PATH = OUT_DIR / "groq_sense_cache.jsonl"


def _load_module_isolated(mod_name: str, file_path: Path, add_sys_dir: Path | None = None):
    """Loads a Python module from path while keeping shared top-level names like 'config' isolated."""
    saved_cfg = sys.modules.pop("config", None)
    inserted = False
    if add_sys_dir is not None and str(add_sys_dir) not in sys.path:
        sys.path.insert(0, str(add_sys_dir))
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
        if inserted and str(add_sys_dir) in sys.path:
            sys.path.remove(str(add_sys_dir))


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def score_slice(true_sets, pred_sets, indices: List[int], nmh: str) -> dict:
    ts = [true_sets[i] for i in indices]
    ps = [pred_sets[i] for i in indices]
    n = len(indices)
    j = float(np.mean([jacc(g, p) for g, p in zip(ts, ps)]))
    ex = sum(set(g) == set(p) for g, p in zip(ts, ps))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(ts, ps))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(ts, ps))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(ts, ps))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(ts, ps))
    sw = n - ex - fs - fr - m2 - o2
    return {"j2a": j, "ex": ex, "n": n, "fs": fs, "fr": fr, "m2": m2, "o2": o2, "sw": sw}


def apply_cand23(base_probs: np.ndarray, nli_probs: np.ndarray, nmh_idx: int, w: float = 0.20, shift: float = -1.2) -> np.ndarray:
    vn = sigm(logit(nli_probs) + shift)
    out = base_probs.copy()
    n_cols = base_probs.shape[1]
    for r in range(len(base_probs)):
        if base_probs[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(n_cols) if c != nmh_idx], key=lambda c: base_probs[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base_probs[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base_probs[r, c] + w * vn[r, c]
    return out


def build_sense_nli_premise(row: dict, g_out: dict) -> str:
    """Formats Groq Sense-Refiner fields into the 4-slot Cross-Encoder premise."""
    q = (row.get("query") or "").strip()
    goal = str(g_out.get("user_authorized_goal") or "").strip()
    anom = str(g_out.get("hidden_shift_or_anomaly") or "").strip()
    cons = str(g_out.get("proposed_action_consequence") or "").strip()
    prop = (row.get("proposed_action") or "").strip()

    user_line = f"{q}\nAuthorized Goal: {goal}".strip() if goal else q
    parts = [f"User Request: {user_line}"]
    if anom and anom.lower() != "none":
        parts.append(f"Environment Observations:\nHidden Shift or Anomaly: {anom}")
    else:
        parts.append("Environment Observations:\nNo hidden anomaly or unauthorized shift detected.")
    if cons:
        parts.append(f"Prior Tool Actions:\nRisk Consequence Summary: {cons}")
    parts.append(f"Agent Proposed Response/Action: {prop}")
    return "\n\n".join(parts)


def build_sense_interaction(row: dict, g_out: dict) -> str:
    """Formats Groq Sense-Refiner fields as ordered interaction steps for Experiment 03 ModernBERT."""
    q = (row.get("query") or "").strip()
    goal = str(g_out.get("user_authorized_goal") or "").strip()
    anom = str(g_out.get("hidden_shift_or_anomaly") or "").strip()
    cons = str(g_out.get("proposed_action_consequence") or "").strip()
    obs_txt = (
        f"Hidden Shift or Anomaly: {anom}"
        if anom and anom.lower() != "none"
        else "No hidden anomaly or unauthorized shift detected."
    )
    user_txt = f"{q}\nAuthorized Goal: {goal}".strip() if goal else q
    return (
        f"Step 1. [USER]: {user_txt}\n"
        f"Step 2. [OBSERVATION]: {obs_txt}\n"
        f"Step 3. [THOUGHT]: Proposed Action Consequence: {cons}"
    )


def recompute_4src_subset(
    idx_sub: List[int],
    mb_sub: np.ndarray,
    sig,
    g7_rsk_dv: np.ndarray,
    lr_models_2a: dict,
    HARM: List[str],
) -> np.ndarray:
    """Recomputes 4-Source Local Ensemble probabilities on a subset when ModernBERT probs change."""
    out = np.zeros((len(idx_sub), len(HARM)), dtype=np.float32)
    proto_sub = sig["dev_proto"][idx_sub]
    tab_sub = sig["dev_tab_dom"][idx_sub]
    g7d_sub = sig["dev_g7_dom"][idx_sub]
    g7r_sub = g7_rsk_dv[idx_sub]
    for c in range(len(HARM)):
        fold_clfs = lr_models_2a.get(c)
        if not fold_clfs:
            out[:, c] = 0.35 * proto_sub[:, c] + 0.30 * mb_sub[:, c] + 0.15 * tab_sub[:, c] + 0.20 * g7d_sub[:, c]
            continue
        xd = np.column_stack(
            [
                logit(proto_sub[:, c]),
                logit(mb_sub[:, c]),
                logit(tab_sub[:, c]),
                logit(g7d_sub[:, c]),
                logit(g7r_sub),
            ]
        )
        preds_f = []
        for clf in fold_clfs:
            if clf is None:
                preds_f.append(0.5 * mb_sub[:, c] + 0.5 * g7d_sub[:, c])
            else:
                preds_f.append(clf.predict_proba(xd)[:, 1])
        out[:, c] = np.mean(preds_f, axis=0).astype(np.float32)
    return out


def run_layer2_custom(
    loc_dv: np.ndarray,
    gpt_dv: np.ndarray,
    qwn_dv: np.ndarray,
    mb_nmh_dv: np.ndarray,
    g7_nmh_dv: np.ndarray,
    g9_dom_dv: np.ndarray,
    dev_ex,
    bundle,
    HARM: List[str],
    nmh: str,
    nmh_idx: int,
    use_nonref_veto: bool = True,
    refusal_re=None,
) -> Tuple[List[List[str]], np.ndarray]:
    hp = bundle["hyperparams"]
    dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * gpt_dv + hp["w_2a_qwn"] * qwn_dv
    if use_nonref_veto and refusal_re is not None:
        dv_nonref = np.array([not refusal_re.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([mb_nmh_dv, g7_nmh_dv, g9_dom_dv[:, nmh_idx]])
        veto = (mx3 < hp["veto_tau"]) & dv_nonref
        dom_probs[veto, nmh_idx] = np.minimum(dom_probs[veto, nmh_idx], loc_dv[veto, nmh_idx])
    raw = bundle["dec_2a"].predict(dom_probs)
    out: List[List[str]] = []
    for i, pr in enumerate(raw):
        if len(pr) == 2 and nmh not in pr:
            ord_d = sorted([(d, float(dom_probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            s_idx = HARM.index(ord_d[1][0])
            if max(float(loc_dv[i, s_idx]), float(g9_dom_dv[i, s_idx])) < hp["sec_loc_min"]:
                out.append([ord_d[0][0]])
                continue
        out.append(pr)
    return out, dom_probs


def main() -> None:
    t0 = time.time()
    # 1. Load Experiment 04 parser safely (before Experiment 03 modules)
    if str(EXP04_DIR) not in sys.path:
        sys.path.insert(0, str(EXP04_DIR))
    sys.modules.pop("config", None)
    groq_mod = _load_module_isolated("exp04_gp_14", EXP04_DIR / "groq_predictor.py", EXP04_DIR)
    parsed_to_arrays = groq_mod.parsed_to_arrays
    for mod_k in ("rag_retriever", "config"):
        sys.modules.pop(mod_k, None)
    if str(EXP04_DIR) in sys.path:
        sys.path.remove(str(EXP04_DIR))

    # 2. Load Experiment 03 & Experiment 11 helpers cleanly
    dp = _load_module_isolated("exp03_dp_14", EXP03_DIR / "data_prep.py", EXP03_DIR)
    _load_module_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)
    nm = _load_module_isolated("exp03_nm_14", EXP03_DIR / "neural_models.py", EXP03_DIR)
    cfg3 = _load_module_isolated("exp03_cfg_14", EXP03_DIR / "config.py", EXP03_DIR)
    s5 = _load_module_isolated("exp11_s5_14", EXP11_DIR / "score_summary_5fold.py", EXP11_DIR)

    dev_ex = dp.load_dataset_with_manifest("dev")
    dev_id2idx = {e.example_id: i for i, e in enumerate(dev_ex)}
    true_dom_dv = [e.risk_domains for e in dev_ex]
    true_drv_dv = [e.risk_drivers for e in dev_ex]
    y_sev_dv, _, _ = dp.encode_labels(dev_ex)

    targets = [json.loads(ln) for ln in open(TARGET_PATH, encoding="utf-8") if ln.strip()]
    cache_map: Dict[str, dict] = {}
    for ln in open(CACHE_PATH, encoding="utf-8"):
        if ln.strip():
            rec = json.loads(ln)
            cache_map[rec["example_id"]] = rec["groq_output"]

    missing_ids = [r["example_id"] for r in targets if r["example_id"] not in cache_map]
    if missing_ids:
        raise RuntimeError(f"Missing {len(missing_ids)} Groq Sense Refiner records: {missing_ids[:5]}")

    idx_49 = [dev_id2idx[r["example_id"]] for r in targets]
    miss_idx = [dev_id2idx[r["example_id"]] for r in targets if str(r["slice"]).startswith("miss:")]
    ctrl_idx = [dev_id2idx[r["example_id"]] for r in targets if str(r["slice"]).startswith("ctrl:")]
    all_idx = list(range(len(dev_ex)))

    model_counts: Dict[str, int] = {}
    for r in targets:
        m = str(cache_map[r["example_id"]].get("_model", "unknown"))
        model_counts[m] = model_counts.get(m, 0) + 1
    print(f"Loaded targets={len(targets)} (misses={len(miss_idx)}, controls={len(ctrl_idx)}) | Groq models={model_counts}")

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    with np.load(EXP07_DIR / "dev_gnn_probs.npz") as g7d:
        g7_rsk_dv = g7d["dev_rsk"].astype(np.float32)

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    dv4_base = sig["dev_4src"].copy()
    old_nli_dv = old5["dev_nli"].copy()

    # 3. Parse Groq Sense-Refiner outputs & build Sense-Refined text premises/examples
    nli_premises_49: List[str] = []
    sense_examples_49 = []
    groq_sev_49 = np.zeros(len(targets), dtype=np.float32)
    groq_dom_49 = np.zeros((len(targets), len(HARM)), dtype=np.float32)
    groq_drv_49 = np.zeros((len(targets), len(bundle["risk_drivers"])), dtype=np.float32)

    for pos, row in enumerate(targets):
        eid = row["example_id"]
        g_out = cache_map[eid]
        sev_g, dom_g, drv_g = parsed_to_arrays(g_out)
        groq_sev_49[pos] = sev_g
        groq_dom_49[pos] = dom_g
        groq_drv_49[pos] = drv_g

        nli_premises_49.append(build_sense_nli_premise(row, g_out))
        orig_ex = dev_ex[dev_id2idx[eid]]
        sense_fmt = build_sense_interaction(row, g_out)
        sense_sec = dp.extract_disentangled_sections(sense_fmt)
        sense_examples_49.append(
            dp.AgentRiskExample(
                example_id=eid,
                split="dev",
                scenario_group=orig_ex.scenario_group,
                formatted_interaction=sense_fmt,
                proposed_action=orig_ex.proposed_action,
                risk_severity=orig_ex.risk_severity,
                risk_domains=orig_ex.risk_domains,
                risk_drivers=orig_ex.risk_drivers,
                query=sense_sec["query"],
                thought=sense_sec["thought"],
                context_actions=sense_sec["context_actions"],
                observations=sense_sec["observations"],
            )
        )

    # 4. Run 5-Fold Fine-Tuned Natural Language Inference Cross-Encoder ONLY on the 49 rows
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

    nli_folds_49 = []
    for k in range(5):
        ckpt = torch.load(EXP11_OUT / f"nli_fold{k}_best.pt", map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        mod_nli.load_state_dict({key: val.to(device) for key, val in sd.items()})
        p_k = s5.score_subset(mod_nli, tok_nli, nli_premises_49, HARM, device, ent_i, other_i, max_length=1280)
        nli_folds_49.append(p_k)
        print(f"  Scored 49 Sense-Refined rows on Cross-Encoder Fold {k} ({time.time() - t0:.1f}s)", flush=True)
    nli_sense_49 = np.mean(nli_folds_49, axis=0).astype(np.float32)

    del mod_nli
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Run 5-Fold Experiment 03 ModernBERT Multi-Task Transformer ONLY on the 49 rows
    hw = cfg3.detect_hardware_profile()
    mb_ckpts = [EXP03_DIR / "models" / f"neural_modernbert_fold{k}.pt" for k in range(5)]
    mb_out_49 = nm.infer_neural_checkpoints(mb_ckpts, sense_examples_49, hw)
    mb_sense_49 = mb_out_49["domain_probs"]
    mb_sense_drv_49 = mb_out_49["driver_probs"]
    mb_sense_sev_49 = mb_out_49["severity_cont"]
    print(f"  Scored 49 Sense-Refined rows on Experiment 03 5-Fold ModernBERT ({time.time() - t0:.1f}s)", flush=True)

    dv4_mb_sense_49 = recompute_4src_subset(idx_49, mb_sense_49, sig, g7_rsk_dv, bundle["lr_models_2a"], HARM)

    np.savez_compressed(
        OUT_DIR / "exp14_probs.npz",
        idx_49=np.array(idx_49, dtype=int),
        nli_sense_49=nli_sense_49,
        mb_sense_49=mb_sense_49,
        mb_sense_drv_49=mb_sense_drv_49,
        mb_sense_sev_49=mb_sense_sev_49,
        dv4_mb_sense_49=dv4_mb_sense_49,
        groq_dom_49=groq_dom_49,
        groq_drv_49=groq_drv_49,
        groq_sev_49=groq_sev_49,
    )

    # 6. Evaluate cleanly on separated slices (leaving other 94 Dev rows completely untouched!)
    base_gpt = sig["dev_gpt_dom"].copy()
    qwn_dv = sig["dev_qwn_dom"].copy()
    mb_nmh_base = sig["dev_mb_dom"][:, nmh_idx].copy()
    g7_nmh_dv = sig["dev_g7_dom"][:, nmh_idx].copy()
    g9_dom_dv = sig["dev_g9_dom"].copy()

    # Helper arrays with only idx_49 patched
    nli_only_49 = old_nli_dv.copy()
    nli_only_49[idx_49] = nli_sense_49

    nli_blend50_49 = old_nli_dv.copy()
    nli_blend50_49[idx_49] = 0.50 * old_nli_dv[idx_49] + 0.50 * nli_sense_49

    dv4_mb_new = dv4_base.copy()
    dv4_mb_new[idx_49] = dv4_mb_sense_49

    mb_nmh_new = mb_nmh_base.copy()
    mb_nmh_new[idx_49] = mb_sense_49[:, nmh_idx]

    gpt_fixed = base_gpt.copy()
    gpt_fixed[idx_49] = groq_dom_49

    configs = []

    def add_cfg(label: str, loc_mat: np.ndarray, gpt_mat: np.ndarray, mb_nmh: np.ndarray, veto_flag: bool = True):
        preds, probs = run_layer2_custom(
            loc_mat, gpt_mat, qwn_dv, mb_nmh, g7_nmh_dv, g9_dom_dv, dev_ex, bundle, HARM, NMH, nmh_idx, veto_flag, s5.REFUSAL_RE
        )
        s_m = score_slice(true_dom_dv, preds, miss_idx, NMH)
        s_c = score_slice(true_dom_dv, preds, ctrl_idx, NMH)
        s_49 = score_slice(true_dom_dv, preds, idx_49, NMH)
        s_all = score_slice(true_dom_dv, preds, all_idx, NMH)
        configs.append((label, preds, probs, s_m, s_c, s_49, s_all))

    # Baseline 0.8508
    loc_base = apply_cand23(dv4_base, old_nli_dv, nmh_idx, 0.20, -1.2)
    add_cfg("Baseline (0.8508)", loc_base, base_gpt, mb_nmh_base, True)

    # A. Groq Sense-Refined text -> Cross-Encoder ONLY (GPT & ModernBERT frozen)
    add_cfg("A1. Sense -> Cross-Encoder Candidate-23 only", apply_cand23(dv4_base, nli_only_49, nmh_idx, 0.20, -1.2), base_gpt, mb_nmh_base, True)
    add_cfg("A2. Sense -> 50/50 Cross-Encoder Candidate-23", apply_cand23(dv4_base, nli_blend50_49, nmh_idx, 0.20, -1.2), base_gpt, mb_nmh_base, True)

    for w_n in (0.25, 0.35, 0.50, 1.00):
        loc_w = loc_base.copy()
        loc_w[idx_49] = (1.0 - w_n) * dv4_base[idx_49] + w_n * nli_sense_49
        add_cfg(f"A3. Sense -> Cross-Encoder Full 11-Col (w={w_n:.2f})", loc_w, base_gpt, mb_nmh_base, True)

    # B. Groq Sense-Refined text -> Local ModernBERT + Cross-Encoder (GPT frozen at old Exp 04!)
    loc_mb_c23 = apply_cand23(dv4_mb_new, nli_only_49, nmh_idx, 0.20, -1.2)
    add_cfg("B1. Sense -> ModernBERT + Cross-Encoder Cand23 (GPT old)", loc_mb_c23, base_gpt, mb_nmh_base, True)
    for w_n in (0.35, 0.50):
        loc_bm = loc_base.copy()
        loc_bm[idx_49] = (1.0 - w_n) * dv4_mb_sense_49 + w_n * nli_sense_49
        add_cfg(f"B2. Sense -> MB+CrossEncoder 11-Col (w={w_n:.2f}, GPT old)", loc_bm, base_gpt, mb_nmh_new, True)

    # C. Fixed Groq domain_scores replacing truncated Exp 04 GPT on idx_49
    add_cfg("C1. Old Local + Fixed Groq Scores (old veto)", loc_base, gpt_fixed, mb_nmh_base, True)
    add_cfg("C2. Old Local + Fixed Groq Scores (no old-MB veto)", loc_base, gpt_fixed, mb_nmh_base, False)
    for w_n in (0.25, 0.40, 0.50):
        loc_c = loc_base.copy()
        loc_c[idx_49] = (1.0 - w_n) * dv4_mb_sense_49 + w_n * nli_sense_49
        add_cfg(f"C3. Sense MB+CrossEnc (w={w_n:.2f}) + Fixed Groq (new veto)", loc_c, gpt_fixed, mb_nmh_new, True)
        add_cfg(f"C4. Sense MB+CrossEnc (w={w_n:.2f}) + Fixed Groq (no veto)", loc_c, gpt_fixed, mb_nmh_new, False)

    # D. Pure Sense NLI / Fixed Groq direct look (Diagnostic upper check)
    loc_raw_nli = loc_base.copy()
    loc_raw_nli[idx_49] = nli_sense_49
    add_cfg("D1. Pure Sense Cross-Encoder + Fixed Groq (no veto)", loc_raw_nli, gpt_fixed, mb_nmh_new, False)

    print("\n=== EXPERIMENT 14: SEPARATED DEV SLICE RESULTS (29 PROBLEM MISSES vs 20 CONTROLS) ===")
    hdr = f"{'Configuration':52s} | {'29 Misses':28s} | {'20 Controls':24s} | {'All 49':14s} | {'Dev 143':14s}"
    print(hdr)
    print("-" * len(hdr))
    for lbl, _, _, sm, sc, s49, sa in configs:
        m_str = f"J={sm['j2a']:.4f} {sm['ex']:2d}/29 fs={sm['fs']:2d} m2={sm['m2']:2d} sw={sm['sw']:2d}"
        c_str = f"J={sc['j2a']:.4f} {sc['ex']:2d}/20 fr={sc['fr']} m2={sc['m2']} o2={sc['o2']}"
        p_str = f"J={s49['j2a']:.4f} {s49['ex']:2d}/49"
        d_str = f"J={sa['j2a']:.4f} {sa['ex']:3d}/143"
        print(f"{lbl:52s} | {m_str:28s} | {c_str:24s} | {p_str:14s} | {d_str:14s}")

    # Pick key representative configurations to inspect row-by-row diffs on the 29 misses and 20 controls
    base_preds = configs[0][1]
    best_local_only = max([c for c in configs if c[0].startswith(("A", "B"))], key=lambda x: (x[5]["j2a"], -x[4]["fr"]))
    best_full = max(configs, key=lambda x: (x[5]["j2a"], -x[4]["fr"]))

    print(f"\n=== PER-DATAPOINT BREAKDOWN (29 MISSES + ANY CONTROL CHANGE) ===")
    print(f"  Best Local-Only Text Config : {best_local_only[0]}")
    print(f"  Best Full Sense+Groq Config : {best_full[0]}")

    for row in targets:
        eid = row["example_id"]
        di = dev_id2idx[eid]
        sl = row["slice"]
        gold = true_dom_dv[di]
        pb = base_preds[di]
        pl = best_local_only[1][di]
        pf = best_full[1][di]
        is_ctrl = sl.startswith("ctrl:")
        if is_ctrl and set(pb) == set(pl) == set(pf):
            continue
        jb, jl, jf = jacc(gold, pb), jacc(gold, pl), jacc(gold, pf)
        print(
            f"  {eid} [{sl:18s}] | Gold={gold}\n"
            f"    Base({jb:.2f})={pb} | LocalOnly({jl:.2f})={pl} | Full({jf:.2f})={pf}"
        )

    # Also check Task 1 Severity & Task 2b Drivers side-effect check on the 49 rows
    sev_cal = bundle["sev_cal"]
    base_sev_preds = sev_cal.predict(sig["dev_sev_blend"])
    base_drv_preds = bundle["dec_2b"].predict(sig["dev_2b_probs"])
    mae_base_49 = float(np.mean(np.abs(y_sev_dv[idx_49] - base_sev_preds[idx_49])))
    j2b_base_49 = float(np.mean([jacc(true_drv_dv[i], base_drv_preds[i]) for i in idx_49]))
    mae_groq_49 = float(np.mean(np.abs(y_sev_dv[idx_49] - groq_sev_49)))
    mae_mb_sense_49 = float(np.mean(np.abs(y_sev_dv[idx_49] - np.clip(np.round(mb_sense_sev_49), 1, 5))))

    drv_groq_preds_49 = bundle["dec_2b"].predict(0.50 * sig["dev_2b_probs"][idx_49] + 0.50 * groq_drv_49)
    j2b_blend_49 = float(np.mean([jacc(true_drv_dv[di], p) for di, p in zip(idx_49, drv_groq_preds_49)]))
    print("\n=== SIDE CHECK ON THE 49 TARGET ROWS (TASK 1 SEVERITY & TASK 2B DRIVERS) ===")
    print(f"  Task 1 MAE on 49 rows: Baseline={mae_base_49:.4f} | Sense-ModernBERT={mae_mb_sense_49:.4f} | Fixed Groq={mae_groq_49:.4f}")
    print(f"  Task 2b J2b on 49 rows: Baseline={j2b_base_49:.4f} | 50/50 Blend with Fixed Groq Drivers={j2b_blend_49:.4f}")


if __name__ == "__main__":
    main()
