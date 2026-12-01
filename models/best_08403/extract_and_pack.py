"""Extracts the verified best ensemble (0.3007 MAE / 0.8403 J2a / 0.7413 J2b) into models/best_08403/."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

BEST_DIR = Path(__file__).resolve().parent
MODELS_DIR = BEST_DIR.parent
ROOT_DIR = MODELS_DIR.parent
EXP_DIR = ROOT_DIR / "experiments"
EXP03_DIR = EXP_DIR / "experiment_03"
EXP04_DIR = EXP_DIR / "experiment_04"
EXP05_DIR = EXP_DIR / "experiment_05"
EXP07_DIR = EXP_DIR / "experiment_07"
EXP09_DIR = EXP_DIR / "experiment_09"
EXP10_DIR = EXP_DIR / "experiment_10"

REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp05():
    saved_cfg = sys.modules.pop("config", None)
    sys.path.insert(0, str(EXP05_DIR))
    try:
        import prototype_experts as pe5
        import train as t5
        return pe5, t5
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if str(EXP05_DIR) in sys.path:
            sys.path.remove(str(EXP05_DIR))


def _load_exp07_vocabs():
    spec = importlib.util.spec_from_file_location("exp07_cfg_pack", EXP07_DIR / "config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.DOMAINS), list(mod.DRIVERS)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def main() -> None:
    ckpt_dir = BEST_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Copy lightweight serialized bundles, prototype weights, and Groq caches
    copy_map = [
        (EXP03_DIR / "models" / "experiment03_bundle.joblib", ckpt_dir / "experiment03_bundle.joblib"),
        (EXP04_DIR / "models" / "experiment04_bundle.joblib", ckpt_dir / "experiment04_bundle.joblib"),
        (EXP05_DIR / "models" / "experiment05_bundle.joblib", ckpt_dir / "experiment05_bundle.joblib"),
        (EXP05_DIR / "models" / "proto_5fold_experts.pt", ckpt_dir / "proto_5fold_experts.pt"),
        (EXP04_DIR / "cache" / "openai_gpt-oss-120b.jsonl", ckpt_dir / "openai_gpt-oss-120b.jsonl"),
        (EXP04_DIR / "cache" / "qwen_qwen3.8-27b.jsonl", ckpt_dir / "qwen_qwen3.8-27b.jsonl"),
    ]
    for src, dst in copy_map:
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
            print(f"Copied {src.name} -> {dst}")

    pe5, t5 = _load_exp05()
    HARM_DOMAINS = list(t5.HARM_DOMAINS)
    RISK_DRIVERS = list(t5.RISK_DRIVERS)
    DOMAINS_07, DRIVERS_07 = _load_exp07_vocabs()
    dom_perm = [DOMAINS_07.index(d) for d in HARM_DOMAINS]
    drv_perm = [DRIVERS_07.index(d) for d in RISK_DRIVERS]
    nmh_idx = HARM_DOMAINS.index("No Material Harm")

    train_ex = t5.load_dataset_with_manifest("train")
    dev_ex = t5.load_dataset_with_manifest("dev")
    splits = t5.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, _ = t5.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]

    c03 = np.load(EXP07_DIR / "output_exp03_gnn" / "exp03_probs_cache.npz")
    with np.load(EXP07_DIR / "oof_gnn_probs.npz") as d:
        g7_or = d["oof_rsk"]
        g7_odv = d["oof_drv"][:, drv_perm].copy()
        g7_od = d["oof_dom"][:, dom_perm].copy()
        g7_od[:, nmh_idx] = 0.65 * g7_od[:, nmh_idx] + 0.35 * (1.0 - g7_or)
    with np.load(EXP07_DIR / "dev_gnn_probs.npz") as d:
        g7_dr = d["dev_rsk"]
        g7_ddv = d["dev_drv"][:, drv_perm].copy()
        g7_dd = d["dev_dom"][:, dom_perm].copy()
        g7_dd[:, nmh_idx] = 0.65 * g7_dd[:, nmh_idx] + 0.35 * (1.0 - g7_dr)
    with np.load(EXP09_DIR / "output" / "oof_joint_probs.npz") as d:
        g9_os, g9_or = d["oof_sev"], d["oof_rsk"]
        g9_od = d["oof_dom"].copy()
        g9_od[:, nmh_idx] = 0.50 * g9_od[:, nmh_idx] + 0.50 * (1.0 - g9_or)
    with np.load(EXP09_DIR / "output" / "dev_joint_probs.npz") as d:
        g9_ds, g9_dr = d["dev_sev"], d["dev_rsk"]
        g9_dd = d["dev_dom"].copy()
        g9_dd[:, nmh_idx] = 0.50 * g9_dd[:, nmh_idx] + 0.50 * (1.0 - g9_dr)
    e10 = np.load(EXP10_DIR / "output" / "exp10_probs.npz")

    # Task 1 Severity Calibrator
    oof_sev_039 = 0.20 * c03["oof_tab_sev"] + 0.35 * c03["oof_mb_sev"] + 0.45 * g9_os
    dev_sev_039 = 0.20 * c03["dev_tab_sev"] + 0.35 * c03["dev_mb_sev"] + 0.45 * g9_ds
    oof_sev_blend = 0.75 * oof_sev_039 + 0.25 * e10["oof_sev"]
    dev_sev_blend = 0.75 * dev_sev_039 + 0.25 * e10["dev_sev"]
    sev_cal = t5.OrdinalSeverityCalibrator().fit(oof_sev_blend, y_sev_tr)

    # Task 2a 4-source LR meta-models + OOF Jaccard decoder
    fold_ckpts = torch.load(ckpt_dir / "proto_5fold_experts.pt", map_location="cpu", weights_only=False)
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

    lr_models = {}
    oof_4src = np.zeros_like(oof_proto)
    dev_4src_f = np.zeros((5, len(dev_ex), len(HARM_DOMAINS)), dtype=np.float32)
    for c in range(len(HARM_DOMAINS)):
        xo = np.column_stack([_logit(oof_proto[:, c]), _logit(c03["oof_mb_dom"][:, c]), _logit(c03["oof_tab_dom"][:, c]), _logit(g7_od[:, c]), _logit(g7_or)])
        xd = np.column_stack([_logit(dev_proto[:, c]), _logit(c03["dev_mb_dom"][:, c]), _logit(c03["dev_tab_dom"][:, c]), _logit(g7_dd[:, c]), _logit(g7_dr)])
        yc = Y_dom_tr[:, c].astype(int)
        if yc.sum() < 4:
            oof_4src[:, c] = 0.35 * oof_proto[:, c] + 0.30 * c03["oof_mb_dom"][:, c] + 0.15 * c03["oof_tab_dom"][:, c] + 0.20 * g7_od[:, c]
            dev_4src_f[:, :, c] = 0.35 * dev_proto[:, c] + 0.30 * c03["dev_mb_dom"][:, c] + 0.15 * c03["dev_tab_dom"][:, c] + 0.20 * g7_dd[:, c]
            lr_models[c] = None
            continue
        fold_clfs = []
        for f, (ti, vi) in enumerate(splits):
            if yc[ti].sum() < 2:
                oof_4src[vi, c] = 0.5 * c03["oof_mb_dom"][vi, c] + 0.5 * g7_od[vi, c]
                dev_4src_f[f, :, c] = 0.5 * c03["dev_mb_dom"][:, c] + 0.5 * g7_dd[:, c]
                fold_clfs.append(None)
                continue
            clf = LogisticRegression(C=0.45, max_iter=500, random_state=42).fit(xo[ti], yc[ti])
            oof_4src[vi, c] = clf.predict_proba(xo[vi])[:, 1]
            dev_4src_f[f, :, c] = clf.predict_proba(xd)[:, 1]
            fold_clfs.append(clf)
        lr_models[c] = fold_clfs
    dev_4src = dev_4src_f.mean(axis=0)
    dec_568 = t5.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_4src, true_dom_tr)

    # Task 2b & Groq caches
    exp04_bundle = joblib.load(ckpt_dir / "experiment04_bundle.joblib")
    retriever = t5._rag4.ScenarioSafeRAGRetriever(train_ex)
    calib_idx = t5._train4._select_stratified_calib_indices(train_ex, 40)
    calib_ex = [train_ex[i] for i in calib_idx]
    groq_cal = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], calib_ex, retriever, k_shot=exp04_bundle["k_shot"])
    dev_groq = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], dev_ex, retriever, k_shot=exp04_bundle["k_shot"])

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
    dev_2b_probs = (1.0 - best_wd) * blended_dv4["driver_probs"] + best_wd * g7_ddv

    # Save exact OOF + Dev arrays and fitted meta bundle
    np.savez_compressed(
        BEST_DIR / "signals_cache.npz",
        oof_sev_blend=oof_sev_blend,
        dev_sev_blend=dev_sev_blend,
        oof_4src=oof_4src,
        dev_4src=dev_4src,
        oof_proto=oof_proto,
        dev_proto=dev_proto,
        oof_mb_dom=c03["oof_mb_dom"],
        dev_mb_dom=c03["dev_mb_dom"],
        oof_tab_dom=c03["oof_tab_dom"],
        dev_tab_dom=c03["dev_tab_dom"],
        oof_g7_dom=g7_od,
        dev_g7_dom=g7_dd,
        oof_g9_dom=g9_od,
        dev_g9_dom=g9_dd,
        oof_10tab_dom=e10["tab_oof_dom"],
        dev_10tab_dom=e10["tab_dev_dom"],
        dev_gpt_dom=dev_groq["openai/gpt-oss-120b"]["domain_probs"],
        dev_qwn_dom=dev_groq["qwen/qwen3.8-27b"]["domain_probs"],
        cal_gpt_dom=groq_cal["openai/gpt-oss-120b"]["domain_probs"],
        cal_qwn_dom=groq_cal["qwen/qwen3.8-27b"]["domain_probs"],
        calib_idx=np.array(calib_idx, dtype=int),
        dev_2b_probs=dev_2b_probs,
    )

    meta_bundle = {
        "harm_domains": HARM_DOMAINS,
        "risk_drivers": RISK_DRIVERS,
        "sev_cal": sev_cal,
        "lr_models_2a": lr_models,
        "dec_2a": dec_568,
        "dec_2b": exp04_bundle["drv_decoder"],
        "hyperparams": {
            "veto_tau": 0.18,
            "sec_loc_min": 0.20,
            "w_2a_loc": 0.55,
            "w_2a_gpt": 0.35,
            "w_2a_qwn": 0.10,
            "w_2b_gnn": best_wd,
        },
        "source_checkpoints": {
            "exp03_mb_folds": "experiments/experiment_03/models/neural_modernbert_fold{0..4}.pt",
            "exp09_joint_folds": "experiments/experiment_09/models/joint_mb_rgat_fold{0..4}.pt",
            "local_extracted": [p.name for _, p in copy_map],
        },
        "verified_dev_metrics": {
            "task1_mae": 0.3007,
            "task2a_jaccard": 0.8403,
            "task2b_jaccard": 0.7413,
        },
    }
    joblib.dump(meta_bundle, BEST_DIR / "best_08403_bundle.joblib")
    print(f"Saved extracted bundle -> {BEST_DIR / 'best_08403_bundle.joblib'}")
    print(f"Saved OOF & Dev signal cache -> {BEST_DIR / 'signals_cache.npz'}")


if __name__ == "__main__":
    main()
