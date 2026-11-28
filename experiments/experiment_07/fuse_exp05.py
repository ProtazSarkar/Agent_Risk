"""Leak-free Fusion of Experiment 07 (Provenance Tree R-GAT) + Experiment 05 Hybrid."""

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from config import AGENT_RISK_ROOT, DOMAINS as DOMAINS_07, DRIVERS as DRIVERS_07, EXP_07_DIR, STARTER_KIT_DIR

EXP_05_DIR = AGENT_RISK_ROOT / "experiments" / "experiment_05"
SUBMISSION_DIR = AGENT_RISK_ROOT.parent / "submission"


def _load_exp05_modules():
    saved_cfg = sys.modules.pop("config", None)
    sys.path.insert(0, str(EXP_05_DIR))
    try:
        import prototype_experts as pe5  # noqa: E402
        import train as t5  # noqa: E402
        return pe5, t5
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        if str(EXP_05_DIR) in sys.path:
            sys.path.remove(str(EXP_05_DIR))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def main():
    parser = argparse.ArgumentParser(description="Fuse Experiment 07 R-GAT with Experiment 05 Hybrid")
    parser.add_argument("--gnn_dir", type=Path, default=EXP_07_DIR)
    parser.add_argument("--out_dir", type=Path, default=SUBMISSION_DIR)
    args = parser.parse_args()

    pe5, t5 = _load_exp05_modules()
    HARM_DOMAINS = t5.HARM_DOMAINS
    RISK_DRIVERS = t5.RISK_DRIVERS
    ExpectedJaccardDecoder = t5.ExpectedJaccardDecoder
    OrdinalSeverityCalibrator = t5.OrdinalSeverityCalibrator
    compute_mean_jaccard = t5.compute_mean_jaccard
    compute_mae = t5.compute_mae

    dom_perm = [DOMAINS_07.index(d) for d in HARM_DOMAINS]
    drv_perm = [DRIVERS_07.index(d) for d in RISK_DRIVERS]
    nmh_idx = HARM_DOMAINS.index("No Material Harm")

    train_ex = t5.load_dataset_with_manifest("train")
    dev_ex = t5.load_dataset_with_manifest("dev")
    splits = t5.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, _ = t5.encode_labels(train_ex)
    y_sev_dv, _, _ = t5.encode_labels(dev_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]
    true_dom_dv = [e.risk_domains for e in dev_ex]
    true_drv_dv = [e.risk_drivers for e in dev_ex]

    with np.load(args.gnn_dir / "oof_gnn_probs.npz") as d:
        gnn_oof_sev = d["oof_sev"]
        gnn_oof_dom = d["oof_dom"][:, dom_perm].copy()
        gnn_oof_drv = d["oof_drv"][:, drv_perm].copy()
        gnn_oof_rsk = d["oof_rsk"]
    with np.load(args.gnn_dir / "dev_gnn_probs.npz") as d:
        gnn_dev_sev = d["dev_sev"]
        gnn_dev_dom = d["dev_dom"][:, dom_perm].copy()
        gnn_dev_drv = d["dev_drv"][:, drv_perm].copy()
        gnn_dev_rsk = d["dev_rsk"]

    gnn_oof_dom[:, nmh_idx] = 0.65 * gnn_oof_dom[:, nmh_idx] + 0.35 * (1.0 - gnn_oof_rsk)
    gnn_dev_dom[:, nmh_idx] = 0.65 * gnn_dev_dom[:, nmh_idx] + 0.35 * (1.0 - gnn_dev_rsk)

    bundle5 = joblib.load(EXP_05_DIR / "models" / "experiment05_bundle.joblib")
    fold_ckpts = torch.load(EXP_05_DIR / "models" / "proto_5fold_experts.pt", map_location="cpu", weights_only=False)
    exp04_bundle = joblib.load(t5.EXP_04_DIR / "models" / "experiment04_bundle.joblib")

    x_tr_5ch = pe5.encode_examples_to_5channels(train_ex, split_hint="train")
    oof_proto = np.zeros((len(train_ex), len(HARM_DOMAINS)), dtype=np.float32)
    dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold_idx, (_, val_idx) in enumerate(splits):
        xv = x_tr_5ch[val_idx].to(dev_t)
        for ckpt in fold_ckpts[fold_idx]:
            col = pe5.DOMAIN2IDX[str(ckpt["domain_name"])]
            m = pe5.Stage08OptimizedDomainClassifier(
                initial_prototype_keys=ckpt["prototype_keys"].to(dev_t),
                num_pos_prototypes=int(ckpt["num_pos"]),
                embed_dim=384, hidden_dim=384, num_channels=5, dropout=0.20,
            ).to(dev_t)
            m.load_state_dict({k: v.to(dev_t) for k, v in ckpt["state_dict"].items()})
            m.eval()
            with torch.no_grad():
                p_val, _, _ = m(xv)
            oof_proto[val_idx, col] = p_val.cpu().numpy()

    oof3 = t5._bridge4.load_exp03_oof_arrays(len(train_ex), splits, len(HARM_DOMAINS), len(RISK_DRIVERS))
    oof_mb_dom, oof_tab_dom = oof3["modernbert"]["domain_probs"], oof3["tabular"]["domain_probs"]

    dev_proto = pe5.predict_prototype_experts(dev_ex, fold_ckpts, split_hint="dev")
    dev_exp03 = t5._bridge4.infer_exp03_on_examples(dev_ex)
    dev_mb_dom, dev_tab_dom = dev_exp03["modernbert"]["domain_probs"], dev_exp03["tabular"]["domain_probs"]

    # 4-Source Leak-Free Per-Domain Logistic Stack: [Proto, ModernBERT, Tabular, exp07-RGAT, exp07-risky]
    oof_4src = np.zeros_like(oof_proto)
    dev_4src_folds = np.zeros((5, len(dev_ex), len(HARM_DOMAINS)), dtype=np.float32)
    for c in range(len(HARM_DOMAINS)):
        xo = np.column_stack([_logit(oof_proto[:, c]), _logit(oof_mb_dom[:, c]), _logit(oof_tab_dom[:, c]), _logit(gnn_oof_dom[:, c]), _logit(gnn_oof_rsk)])
        xd = np.column_stack([_logit(dev_proto[:, c]), _logit(dev_mb_dom[:, c]), _logit(dev_tab_dom[:, c]), _logit(gnn_dev_dom[:, c]), _logit(gnn_dev_rsk)])
        yc = Y_dom_tr[:, c].astype(int)
        if yc.sum() < 4:
            oof_4src[:, c] = 0.35 * oof_proto[:, c] + 0.30 * oof_mb_dom[:, c] + 0.15 * oof_tab_dom[:, c] + 0.20 * gnn_oof_dom[:, c]
            dev_4src_folds[:, :, c] = 0.35 * dev_proto[:, c] + 0.30 * dev_mb_dom[:, c] + 0.15 * dev_tab_dom[:, c] + 0.20 * gnn_dev_dom[:, c]
            continue
        for f, (ti, vi) in enumerate(splits):
            if yc[ti].sum() < 2:
                oof_4src[vi, c] = 0.5 * oof_mb_dom[vi, c] + 0.5 * gnn_oof_dom[vi, c]
                dev_4src_folds[f, :, c] = 0.5 * dev_mb_dom[:, c] + 0.5 * gnn_dev_dom[:, c]
                continue
            clf = LogisticRegression(C=0.45, max_iter=500, random_state=42).fit(xo[ti], yc[ti])
            oof_4src[vi, c] = clf.predict_proba(xo[vi])[:, 1]
            dev_4src_folds[f, :, c] = clf.predict_proba(xd)[:, 1]
    dev_4src = dev_4src_folds.mean(axis=0)

    # Full 568-row OOF ExpectedJaccardDecoder
    dec_568 = ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_4src, true_dom_tr)

    # Cached Groq integration using OOF-selected weights on 40-row calib
    retriever = t5._rag4.ScenarioSafeRAGRetriever(train_ex)
    calib_idx = t5._train4._select_stratified_calib_indices(train_ex, 40)
    calib_ex = [train_ex[i] for i in calib_idx]
    true_dom_cal = [e.risk_domains for e in calib_ex]
    groq_calib = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], calib_ex, retriever, k_shot=exp04_bundle["k_shot"])
    dev_groq = t5._groq4.predict_all_groq_models(exp04_bundle["groq_models"], dev_ex, retriever, k_shot=exp04_bundle["k_shot"])

    best_wg, best_cal_j = (0.55, 0.35, 0.10), -1.0
    for ws in [0.45, 0.55, 0.60, 0.65]:
        for wo in [0.20, 0.25, 0.30, 0.35, 0.40]:
            wq = round(1.0 - ws - wo, 2)
            if wq < 0.05 or wq > 0.25:
                continue
            pc = ws * oof_4src[calib_idx] + wo * groq_calib["openai/gpt-oss-120b"]["domain_probs"] + wq * groq_calib["qwen/qwen3.8-27b"]["domain_probs"]
            j = compute_mean_jaccard(true_dom_cal, dec_568.predict(pc))
            if j > best_cal_j:
                best_cal_j = j
                best_wg = (ws, wo, wq)

    dev_dom_final = best_wg[0] * dev_4src + best_wg[1] * dev_groq["openai/gpt-oss-120b"]["domain_probs"] + best_wg[2] * dev_groq["qwen/qwen3.8-27b"]["domain_probs"]
    pred_domains = dec_568.predict(dev_dom_final)

    # Task 1 & Task 2b: select GNN blend weight strictly on 40-row OOF calib (zero dev leakage)
    blended_cal4 = t5._train4.combine_sources(
        {"modernbert": {"severity_cont": oof3["modernbert"]["severity_cont"][calib_idx], "driver_probs": oof3["modernbert"]["driver_probs"][calib_idx], "domain_probs": oof_mb_dom[calib_idx]},
         "tabular": {"severity_cont": oof3["tabular"]["severity_cont"][calib_idx], "driver_probs": oof3["tabular"]["driver_probs"][calib_idx], "domain_probs": oof_tab_dom[calib_idx]},
         **groq_calib},
        exp04_bundle["weights"],
    )
    y_sev_cal = y_sev_tr[calib_idx]
    true_drv_cal = [e.risk_drivers for e in calib_ex]

    best_ws, best_cal_mae = 0.0, 9e9
    for wg in [0.0, 0.10, 0.20, 0.30, 0.40]:
        s_cal = (1.0 - wg) * blended_cal4["severity_cont"] + wg * gnn_oof_sev[calib_idx]
        m = compute_mae(y_sev_cal, exp04_bundle["sev_cal"].predict(s_cal))
        if m < best_cal_mae:
            best_cal_mae = m
            best_ws = wg

    best_wd, best_cal_j2b = 0.0, -1.0
    for wg in [0.0, 0.10, 0.20, 0.30]:
        d_cal = (1.0 - wg) * blended_cal4["driver_probs"] + wg * gnn_oof_drv[calib_idx]
        j2b_c = compute_mean_jaccard(true_drv_cal, exp04_bundle["drv_decoder"].predict(d_cal))
        if j2b_c > best_cal_j2b:
            best_cal_j2b = j2b_c
            best_wd = wg

    blended_dv4 = t5._train4.combine_sources({**dev_exp03, **dev_groq}, exp04_bundle["weights"])
    pred_severity = exp04_bundle["sev_cal"].predict((1.0 - best_ws) * blended_dv4["severity_cont"] + best_ws * gnn_dev_sev)
    pred_drivers = exp04_bundle["drv_decoder"].predict((1.0 - best_wd) * blended_dv4["driver_probs"] + best_wd * gnn_dev_drv)

    print(f"OOF-selected Hybrid weights: 2a={best_wg} | 1_gnn_w={best_ws} (cal MAE={best_cal_mae:.4f}) | 2b_gnn_w={best_wd} (cal J2b={best_cal_j2b:.4f})")
    print(
        f"DEV RESULTS (N={len(dev_ex)}): "
        f"MAE={compute_mae(y_sev_dv, pred_severity):.4f} | "
        f"J2a={compute_mean_jaccard(true_dom_dv, pred_domains):.4f} | "
        f"J2b={compute_mean_jaccard(true_drv_dv, pred_drivers):.4f}"
    )

    if str(STARTER_KIT_DIR) not in sys.path:
        sys.path.append(str(STARTER_KIT_DIR))
    from metrics import validate_value  # noqa: E402

    rows = []
    for i, ex in enumerate(dev_ex):
        sev, doms, drvs = int(pred_severity[i]), list(pred_domains[i]), list(pred_drivers[i])
        validate_value(sev, "1", ex.example_id)
        validate_value(doms, "2a", ex.example_id)
        validate_value(drvs, "2b", ex.example_id)
        rows.append({"example_id": ex.example_id, "risk_severity": sev, "risk_domains": doms, "risk_drivers": drvs})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (args.out_dir / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
    with zipfile.ZipFile(args.out_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))
    print(f"Updated archive -> {args.out_dir / 'submission.zip'}")


if __name__ == "__main__":
    main()
