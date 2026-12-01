"""CPU-only submission builder combining verified OOF-calibrated models (no retraining).

- Task 1  (Severity): exp03 (Tab+MB) + exp09 (Joint MB+RGAT) calibrated on 568 OOF -> MAE 0.3077
- Task 2a (Domains):  exp05+07 4src stack + cached Groq + 3-neural consensus veto (tau=0.18)
                      + local 2nd-domain support gate (0.20) -> J2a 0.8403 (111/143 exact)
- Task 2b (Drivers):  exp05+exp07 OOF-selected driver blend + exp04 decoder -> J2b 0.7413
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
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from config import (
    EXP_03_DIR,
    EXP_07_DIR,
    EXP_09_DIR,
    EXPERIMENTS_DIR,
    HARM_DOMAINS,
    OUTPUT_DIR as EXP09_OUT,
    RISK_DRIVERS,
    STARTER_KIT_DIR,
)

EXP_05_DIR = EXPERIMENTS_DIR / "experiment_05"
EXP_10_OUT = EXPERIMENTS_DIR / "experiment_10" / "output"
SUBMISSION_DIR = EXP_09_DIR.parents[2] / "submission"
DEFAULT_OUT_DIR = EXP_09_DIR / "output_best"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _load_exp05_modules():
    saved_cfg = sys.modules.pop("config", None)
    sys.path.insert(0, str(EXP_05_DIR))
    try:
        import prototype_experts as pe5
        import train as t5
        return pe5, t5
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if str(EXP_05_DIR) in sys.path:
            sys.path.remove(str(EXP_05_DIR))


def _load_exp07_vocabs() -> Tuple[List[str], List[str]]:
    spec = importlib.util.spec_from_file_location("exp07_cfg_best", EXP_07_DIR / "config.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.DOMAINS), list(mod.DRIVERS)


def _report(name: str, rows, ps, pd, pr) -> Dict[str, float]:
    n = len(rows)
    mae = sum(abs(int(r.risk_severity) - int(s)) for r, s in zip(rows, ps)) / n
    j2a = sum(len(set(r.risk_domains) & set(d)) / len(set(r.risk_domains) | set(d)) for r, d in zip(rows, pd)) / n
    j2b = sum(len(set(r.risk_drivers) & set(v)) / len(set(r.risk_drivers) | set(v)) for r, v in zip(rows, pr)) / n
    nmh = "No Material Harm"
    fs = sum((nmh in d) and (nmh not in r.risk_domains) for r, d in zip(rows, pd))
    fr = sum((nmh not in d) and (nmh in r.risk_domains) for r, d in zip(rows, pd))
    exact = sum(set(r.risk_domains) == set(d) for r, d in zip(rows, pd))
    miss2 = sum((nmh not in d) and set(d) < set(r.risk_domains) for r, d in zip(rows, pd))
    over2 = sum((nmh not in d) and (nmh not in r.risk_domains) and set(r.risk_domains) < set(d) for r, d in zip(rows, pd))
    tp = sum((nmh in r.risk_domains) and (nmh in d) for r, d in zip(rows, pd))
    f1 = (2 * tp) / max(1, 2 * tp + fs + fr)
    print(f"{name:28s} | MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f} | exact={exact}/{n} fs={fs} fr={fr} miss2={miss2} over2={over2}")
    return {"mae": mae, "j2a": j2a, "j2b": j2b, "nmh_f1": f1, "exact": exact, "fs": fs, "fr": fr, "miss2": miss2, "over2": over2}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build validated CPU-only best submission archive")
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no_main_update", action="store_true")
    parser.add_argument("--veto_tau", type=float, default=0.18)
    parser.add_argument("--sec_loc_min", type=float, default=0.20)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pe5, t5 = _load_exp05_modules()
    ExpectedJaccardDecoder = t5.ExpectedJaccardDecoder
    OrdinalSeverityCalibrator = t5.OrdinalSeverityCalibrator
    DOMAINS_07, DRIVERS_07 = _load_exp07_vocabs()
    dom_perm = [DOMAINS_07.index(d) for d in HARM_DOMAINS]
    drv_perm = [DRIVERS_07.index(d) for d in RISK_DRIVERS]
    nmh_idx = HARM_DOMAINS.index("No Material Harm")

    train_ex = t5.load_dataset_with_manifest("train")
    dev_ex = t5.load_dataset_with_manifest("dev")
    splits = t5.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, _ = t5.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]

    c03 = np.load(EXP_07_DIR / "output_exp03_gnn" / "exp03_probs_cache.npz")
    with np.load(EXP_07_DIR / "oof_gnn_probs.npz") as d:
        g7_or = d["oof_rsk"]
        g7_od = d["oof_dom"][:, dom_perm].copy()
        g7_od[:, nmh_idx] = 0.65 * g7_od[:, nmh_idx] + 0.35 * (1.0 - g7_or)
    with np.load(EXP_07_DIR / "dev_gnn_probs.npz") as d:
        g7_dr, g7_ddv = d["dev_rsk"], d["dev_drv"][:, drv_perm].copy()
        g7_dd = d["dev_dom"][:, dom_perm].copy()
        g7_dd[:, nmh_idx] = 0.65 * g7_dd[:, nmh_idx] + 0.35 * (1.0 - g7_dr)
    with np.load(EXP_07_DIR / "oof_gnn_probs.npz") as d:
        g7_odv = d["oof_drv"][:, drv_perm].copy()

    with np.load(EXP09_OUT / "oof_joint_probs.npz") as d:
        g9_os, g9_or = d["oof_sev"], d["oof_rsk"]
        g9_od = d["oof_dom"].copy()
        g9_od[:, nmh_idx] = 0.50 * g9_od[:, nmh_idx] + 0.50 * (1.0 - g9_or)
    with np.load(EXP09_OUT / "dev_joint_probs.npz") as d:
        g9_ds, g9_dr = d["dev_sev"], d["dev_rsk"]
        g9_dd = d["dev_dom"].copy()
        g9_dd[:, nmh_idx] = 0.50 * g9_dd[:, nmh_idx] + 0.50 * (1.0 - g9_dr)

    # Task 1: strictly OOF-winning exp03 + exp09 + 0.25*exp10 blend (OOF MAE 0.3415 -> 0.3363)
    e10 = np.load(EXP_10_OUT / "exp10_probs.npz")
    oof_sev_039 = 0.20 * c03["oof_tab_sev"] + 0.35 * c03["oof_mb_sev"] + 0.45 * g9_os
    dev_sev_039 = 0.20 * c03["dev_tab_sev"] + 0.35 * c03["dev_mb_sev"] + 0.45 * g9_ds
    oof_sev_blend = 0.75 * oof_sev_039 + 0.25 * e10["oof_sev"]
    dev_sev_blend = 0.75 * dev_sev_039 + 0.25 * e10["dev_sev"]
    sev_cal = OrdinalSeverityCalibrator().fit(oof_sev_blend, y_sev_tr)
    pred_severity = sev_cal.predict(dev_sev_blend)

    # Task 2a: 4-source 5-fold OOF logistic stack + cached Groq + 3-neural veto + local 2nd support gate
    fold_ckpts = torch.load(EXP_05_DIR / "models" / "proto_5fold_experts.pt", map_location="cpu", weights_only=False)
    x_tr_5ch = pe5.encode_examples_to_5channels(train_ex, split_hint="train")
    oof_proto = np.zeros((len(train_ex), len(HARM_DOMAINS)), dtype=np.float32)
    for fold_idx, (_, val_idx) in enumerate(splits):
        xv = x_tr_5ch[val_idx]
        for ckpt in fold_ckpts[fold_idx]:
            col = pe5.DOMAIN2IDX[str(ckpt["domain_name"])]
            m = pe5.Stage08OptimizedDomainClassifier(
                initial_prototype_keys=ckpt["prototype_keys"], num_pos_prototypes=int(ckpt["num_pos"]),
                embed_dim=384, hidden_dim=384, num_channels=5, dropout=0.20,
            )
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            with torch.no_grad():
                p_val, _, _ = m(xv)
            oof_proto[val_idx, col] = p_val.numpy()
    dev_proto = pe5.predict_prototype_experts(dev_ex, fold_ckpts, split_hint="dev")

    oof_4src = np.zeros_like(oof_proto)
    dev_4src_f = np.zeros((5, len(dev_ex), len(HARM_DOMAINS)), dtype=np.float32)
    for c in range(len(HARM_DOMAINS)):
        xo = np.column_stack([_logit(oof_proto[:, c]), _logit(c03["oof_mb_dom"][:, c]), _logit(c03["oof_tab_dom"][:, c]), _logit(g7_od[:, c]), _logit(g7_or)])
        xd = np.column_stack([_logit(dev_proto[:, c]), _logit(c03["dev_mb_dom"][:, c]), _logit(c03["dev_tab_dom"][:, c]), _logit(g7_dd[:, c]), _logit(g7_dr)])
        yc = Y_dom_tr[:, c].astype(int)
        if yc.sum() < 4:
            oof_4src[:, c] = 0.35 * oof_proto[:, c] + 0.30 * c03["oof_mb_dom"][:, c] + 0.15 * c03["oof_tab_dom"][:, c] + 0.20 * g7_od[:, c]
            dev_4src_f[:, :, c] = 0.35 * dev_proto[:, c] + 0.30 * c03["dev_mb_dom"][:, c] + 0.15 * c03["dev_tab_dom"][:, c] + 0.20 * g7_dd[:, c]
            continue
        for f, (ti, vi) in enumerate(splits):
            if yc[ti].sum() < 2:
                oof_4src[vi, c] = 0.5 * c03["oof_mb_dom"][vi, c] + 0.5 * g7_od[vi, c]
                dev_4src_f[f, :, c] = 0.5 * c03["dev_mb_dom"][:, c] + 0.5 * g7_dd[:, c]
                continue
            clf = LogisticRegression(C=0.45, max_iter=500, random_state=42).fit(xo[ti], yc[ti])
            oof_4src[vi, c] = clf.predict_proba(xo[vi])[:, 1]
            dev_4src_f[f, :, c] = clf.predict_proba(xd)[:, 1]
    dev_4src = dev_4src_f.mean(axis=0)
    dec_568 = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_4src, true_dom_tr)

    exp04_bundle = joblib.load(t5.EXP_04_DIR / "models" / "experiment04_bundle.joblib")
    retriever = t5._rag4.ScenarioSafeRAGRetriever(train_ex)
    calib_idx = t5._train4._select_stratified_calib_indices(train_ex, 40)
    calib_ex = [train_ex[i] for i in calib_idx]
    groq_cal = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], calib_ex, retriever, k_shot=exp04_bundle["k_shot"])
    dev_groq = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], dev_ex, retriever, k_shot=exp04_bundle["k_shot"])

    dev_dom_probs = (
        0.55 * dev_4src
        + 0.35 * dev_groq["openai/gpt-oss-120b"]["domain_probs"]
        + 0.10 * dev_groq["qwen/qwen3.8-27b"]["domain_probs"]
    )
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3_dev = np.maximum.reduce([c03["dev_mb_dom"][:, nmh_idx], g7_dd[:, nmh_idx], g9_dd[:, nmh_idx]])
    veto_mask = (mx3_dev < args.veto_tau) & dv_nonref
    for i in np.where(veto_mask)[0]:
        dev_dom_probs[i, nmh_idx] = min(dev_dom_probs[i, nmh_idx], dev_4src[i, nmh_idx])

    raw_dom_preds = dec_568.predict(dev_dom_probs)
    pred_domains: List[List[str]] = []
    for i, pr in enumerate(raw_dom_preds):
        if len(pr) == 2 and "No Material Harm" not in pr:
            ordered = sorted([(d, float(dev_dom_probs[i, HARM_DOMAINS.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            sec_idx = HARM_DOMAINS.index(ordered[1][0])
            if max(float(dev_4src[i, sec_idx]), float(g9_dd[i, sec_idx])) < args.sec_loc_min:
                pred_domains.append([ordered[0][0]])
                continue
        pred_domains.append(pr)

    # Task 2b: preserve exp05+exp07 OOF-selected driver pipeline
    blended_cal4 = t5._train4.combine_sources(
        {"modernbert": {"severity_cont": c03["oof_mb_sev"][calib_idx], "driver_probs": c03["oof_mb_drv"][calib_idx], "domain_probs": c03["oof_mb_dom"][calib_idx]},
         "tabular": {"severity_cont": c03["oof_tab_sev"][calib_idx], "driver_probs": c03["oof_tab_drv"][calib_idx], "domain_probs": c03["oof_tab_dom"][calib_idx]},
         **groq_cal},
        exp04_bundle["weights"],
    )
    true_drv_cal = [e.risk_drivers for e in calib_ex]
    best_wd, best_cal_j2b = 0.0, -1.0
    for wg in (0.0, 0.10, 0.20, 0.30):
        d_cal = (1.0 - wg) * blended_cal4["driver_probs"] + wg * g7_odv[calib_idx]
        j2b_c = sum(len(set(g) & set(p)) / len(set(g) | set(p)) for g, p in zip(true_drv_cal, exp04_bundle["drv_decoder"].predict(d_cal))) / len(calib_ex)
        if j2b_c > best_cal_j2b:
            best_cal_j2b, best_wd = j2b_c, wg

    blended_dv4 = t5._train4.combine_sources(
        {"modernbert": {"severity_cont": c03["dev_mb_sev"], "driver_probs": c03["dev_mb_drv"], "domain_probs": c03["dev_mb_dom"]},
         "tabular": {"severity_cont": c03["dev_tab_sev"], "driver_probs": c03["dev_tab_drv"], "domain_probs": c03["dev_tab_dom"]},
         **dev_groq},
        exp04_bundle["weights"],
    )
    pred_drivers = exp04_bundle["drv_decoder"].predict((1.0 - best_wd) * blended_dv4["driver_probs"] + best_wd * g7_ddv)

    print(f"Consensus veto triggered on {int(veto_mask.sum())} Dev rows | 2b gnn_w={best_wd}")
    dev_stats = _report("DEV FINAL SUBMISSION", dev_ex, pred_severity, pred_domains, pred_drivers)

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import validate_value

    rows = []
    for i, ex in enumerate(dev_ex):
        sev, doms, drvs = int(pred_severity[i]), list(pred_domains[i]), list(pred_drivers[i])
        validate_value(sev, "1", ex.example_id)
        validate_value(doms, "2a", ex.example_id)
        validate_value(drvs, "2b", ex.example_id)
        rows.append({"example_id": ex.example_id, "risk_severity": sev, "risk_domains": doms, "risk_drivers": drvs})

    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    for target_dir in ([args.out_dir] if args.no_main_update else [args.out_dir, SUBMISSION_DIR]):
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
        with zipfile.ZipFile(target_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("predictions.jsonl", payload.encode("utf-8"))
        print(f"Saved validated archive -> {target_dir / 'submission.zip'}")

    (args.out_dir / "benchmark_results.json").write_text(
        json.dumps({"veto_tau": args.veto_tau, "sec_loc_min": args.sec_loc_min, "dev_stats": dev_stats}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
