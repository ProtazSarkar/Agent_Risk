"""End-to-End Experiment 08 Pipeline: Dual R-GAT v2 + ModernBERT-Prov + Tabular + Nested OOF Stacking."""

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

from config import DOMAINS, DRIVERS, OUT_DIR, encode_targets, get_device, load_exp03_decoders, load_splits
from dual_embeddings import attach_dual_embeddings, load_or_extract_dual_embeddings
from dual_rgat import train_5fold_dual_rgat
from graph_builder import build_provenance_graph
from sequence_encoder import train_5fold_sequence
from tabular_channel import train_5fold_tabular


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def nested_per_domain_stack(
    oof_sources: List[np.ndarray],
    dev_sources: List[np.ndarray],
    oof_risky: np.ndarray,
    dev_risky: np.ndarray,
    y_mat: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-label Logistic calibration strictly via nested 5-fold GroupKFold OOF."""
    n_rows, n_cols = y_mat.shape
    n_dev = dev_sources[0].shape[0]
    oof_stacked = np.zeros((n_rows, n_cols), dtype=np.float32)
    dev_stacked_folds = np.zeros((5, n_dev, n_cols), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)

    for col in range(n_cols):
        x_oof = np.column_stack([_logit(src[:, col]) for src in oof_sources] + [_logit(oof_risky)])
        x_dev = np.column_stack([_logit(src[:, col]) for src in dev_sources] + [_logit(dev_risky)])
        yc = y_mat[:, col].astype(int)
        if yc.sum() < 4:
            # Blend raw source probabilities directly for ultra-rare labels
            oof_stacked[:, col] = 0.45 * oof_sources[0][:, col] + 0.35 * oof_sources[1][:, col] + 0.20 * oof_sources[2][:, col]
            dev_stacked_folds[:, :, col] = 0.45 * dev_sources[0][:, col] + 0.35 * dev_sources[1][:, col] + 0.20 * dev_sources[2][:, col]
            continue

        for fold_idx, (tr_i, va_i) in enumerate(gkf.split(x_oof, groups=groups)):
            if yc[tr_i].sum() < 2:
                oof_stacked[va_i, col] = 0.45 * oof_sources[0][va_i, col] + 0.35 * oof_sources[1][va_i, col] + 0.20 * oof_sources[2][va_i, col]
                dev_stacked_folds[fold_idx, :, col] = 0.45 * dev_sources[0][:, col] + 0.35 * dev_sources[1][:, col] + 0.20 * dev_sources[2][:, col]
                continue
            clf = LogisticRegression(C=0.45, max_iter=500, random_state=42)
            clf.fit(x_oof[tr_i], yc[tr_i])
            oof_stacked[va_i, col] = clf.predict_proba(x_oof[va_i])[:, 1]
            dev_stacked_folds[fold_idx, :, col] = clf.predict_proba(x_dev)[:, 1]

    return oof_stacked, dev_stacked_folds.mean(axis=0).astype(np.float32)


def nested_severity_stack(
    oof_sevs: List[np.ndarray], dev_sevs: List[np.ndarray], y_sev: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_oof = np.column_stack(oof_sevs)
    x_dev = np.column_stack(dev_sevs)
    oof_out = np.zeros(len(y_sev), dtype=np.float32)
    dev_folds = np.zeros((5, x_dev.shape[0]), dtype=np.float32)
    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_i, va_i) in enumerate(gkf.split(x_oof, groups=groups)):
        reg = Ridge(alpha=5.0, positive=True)
        reg.fit(x_oof[tr_i], y_sev[tr_i].astype(np.float32))
        oof_out[va_i] = reg.predict(x_oof[va_i])
        dev_folds[fold_idx] = reg.predict(x_dev)
    return oof_out, dev_folds.mean(axis=0).astype(np.float32)


def evaluate_with_buckets(name: str, rows: List[dict], ps, pd, pr) -> Dict[str, float]:
    n = len(rows)
    mae = sum(abs(int(r["risk_severity"]) - int(s)) for r, s in zip(rows, ps)) / n
    j2a = sum(len(set(r["risk_domains"]) & set(d)) / len(set(r["risk_domains"]) | set(d)) for r, d in zip(rows, pd)) / n
    j2b = sum(len(set(r["risk_drivers"]) & set(v)) / len(set(r["risk_drivers"]) | set(v)) for r, v in zip(rows, pr)) / n
    nmh = "No Material Harm"
    fs = sum((nmh in d) and (nmh not in r["risk_domains"]) for r, d in zip(rows, pd))
    fr = sum((nmh not in d) and (nmh in r["risk_domains"]) for r, d in zip(rows, pd))
    exact = sum(set(r["risk_domains"]) == set(d) for r, d in zip(rows, pd))
    miss2 = sum((nmh not in d) and set(d) < set(r["risk_domains"]) for r, d in zip(rows, pd))
    over2 = sum((nmh not in d) and (nmh not in r["risk_domains"]) and set(r["risk_domains"]) < set(d) for r, d in zip(rows, pd))
    tp = sum((nmh in r["risk_domains"]) and (nmh in d) for r, d in zip(rows, pd))
    f1 = (2 * tp) / max(1, 2 * tp + fs + fr)
    print(f"{name:22s} | MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f} | exact={exact}/{n} fs={fs} fr={fr} miss2={miss2} over2={over2}")
    return {"mae": mae, "j2a": j2a, "j2b": j2b, "nmh_f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Experiment 08 Dual-RGAT v2 + ModernBERT-Prov + Tabular")
    parser.add_argument("--out_dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip_seq", action="store_true", help="Skip ModernBERT-base sequence stream")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    train_rows, dev_rows, _ = load_splits()
    y_sev_train, y_dom_train, y_drv_train = encode_targets(train_rows)
    groups_train = np.array([r["scenario_group"] for r in train_rows])

    train_graphs = [build_provenance_graph(r) for r in train_rows]
    dev_graphs = [build_provenance_graph(r) for r in dev_rows]

    print("=== Stream 1: Tabular Provenance Channel ===")
    tab_os, tab_od, tab_or, tab_ds, tab_dd, tab_dr = train_5fold_tabular(
        train_graphs, dev_graphs, y_sev_train, y_dom_train, y_drv_train, groups_train, seed=args.seed
    )

    print("=== Stream 2: Dual-Encoder Per-Step Embeddings + ProvenanceTreeRGATv2 ===")
    emb_bundle = load_or_extract_dual_embeddings(
        train_graphs, dev_graphs, cache_file=args.out_dir / "dual_step_embs.npz", device=device
    )
    bge_dim, qwen_dim, aux_dim = attach_dual_embeddings(train_graphs, emb_bundle["bge_tr"], emb_bundle["qwen_tr"], emb_bundle["tr_cnts"])
    attach_dual_embeddings(dev_graphs, emb_bundle["bge_dv"], emb_bundle["qwen_dv"], emb_bundle["dv_cnts"])
    gnn_os, gnn_od, gnn_or, gnn_ok, gnn_ds, gnn_dd, gnn_dr, gnn_dk = train_5fold_dual_rgat(
        train_graphs, dev_graphs, train_rows, y_sev_train, y_dom_train, y_drv_train, groups_train,
        bge_dim=bge_dim, qwen_dim=qwen_dim, aux_dim=aux_dim,
        dom_proto=emb_bundle["dom_proto"], drv_proto=emb_bundle["drv_proto"],
        device=device, seed=args.seed,
    )

    if args.skip_seq:
        seq_os, seq_od, seq_or = gnn_os, gnn_od, gnn_or
        seq_ds, seq_dd, seq_dr = gnn_ds, gnn_dd, gnn_dr
    else:
        print("=== Stream 3: Provenance-Annotated ModernBERT-base (5-Fold) ===")
        seq_os, seq_od, seq_or, seq_ds, seq_dd, seq_dr = train_5fold_sequence(
            train_graphs, dev_graphs, train_rows, y_sev_train, y_dom_train, y_drv_train, groups_train,
            device=device, seed=args.seed,
        )

    oof_dom_st, dev_dom_st = nested_per_domain_stack(
        [gnn_od, seq_od, tab_od], [gnn_dd, seq_dd, tab_dd], gnn_ok, gnn_dk, y_dom_train, groups_train
    )
    oof_drv_st, dev_drv_st = nested_per_domain_stack(
        [gnn_or, seq_or, tab_or], [gnn_dr, seq_dr, tab_dr], gnn_ok, gnn_dk, y_drv_train, groups_train
    )
    oof_sev_st, dev_sev_st = nested_severity_stack([gnn_os, seq_os, tab_os], [gnn_ds, seq_ds, tab_ds], y_sev_train, groups_train)

    ExpectedJaccardDecoder, OrdinalSeverityCalibrator = load_exp03_decoders()
    nmh_idx = DOMAINS.index("No Material Harm")
    gnn_od_f = gnn_od.copy(); gnn_dd_f = gnn_dd.copy()
    gnn_od_f[:, nmh_idx] = 0.65 * gnn_od[:, nmh_idx] + 0.35 * (1.0 - gnn_ok)
    gnn_dd_f[:, nmh_idx] = 0.65 * gnn_dd[:, nmh_idx] + 0.35 * (1.0 - gnn_dk)

    print("\n=== Ablation Summary (Dev N=143, calibrated strictly on OOF) ===")
    for tag, os_, od_, or_, ds_, dd_, dr_ in [
        ("Tabular-Prov", tab_os, tab_od, tab_or, tab_ds, tab_dd, tab_dr),
        ("RGAT-v2-Dual", gnn_os, gnn_od_f, gnn_or, gnn_ds, gnn_dd_f, gnn_dr),
        ("ModernBERT-Prov", seq_os, seq_od, seq_or, seq_ds, seq_dd, seq_dr),
        ("EXP08-Hybrid", oof_sev_st, oof_dom_st, oof_drv_st, dev_sev_st, dev_dom_st, dev_drv_st),
    ]:
        d_dec = ExpectedJaccardDecoder(DOMAINS, "No Material Harm").fit(od_, [r["risk_domains"] for r in train_rows])
        r_dec = ExpectedJaccardDecoder(DRIVERS, "No Material Risk").fit(or_, [r["risk_drivers"] for r in train_rows])
        s_cal = OrdinalSeverityCalibrator().fit(os_, y_sev_train)
        p_s, p_d, p_r = s_cal.predict(ds_), d_dec.predict(dd_), r_dec.predict(dr_)
        evaluate_with_buckets(tag, dev_rows, p_s, p_d, p_r)

    np.savez(
        args.out_dir / "oof_exp08_probs.npz",
        oof_sev=oof_sev_st, oof_dom=oof_dom_st, oof_drv=oof_drv_st,
        rgat_sev=gnn_os, rgat_dom=gnn_od_f, rgat_drv=gnn_or, rgat_rsk=gnn_ok,
        seq_sev=seq_os, seq_dom=seq_od, seq_drv=seq_or,
        tab_sev=tab_os, tab_dom=tab_od, tab_drv=tab_or,
    )
    np.savez(
        args.out_dir / "dev_exp08_probs.npz",
        dev_sev=dev_sev_st, dev_dom=dev_dom_st, dev_drv=dev_drv_st,
        rgat_sev=gnn_ds, rgat_dom=gnn_dd_f, rgat_drv=gnn_dr, rgat_rsk=gnn_dk,
        seq_sev=seq_ds, seq_dom=seq_dd, seq_drv=seq_dr,
        tab_sev=tab_ds, tab_dom=tab_dd, tab_drv=tab_dr,
    )

    # Export final calibrated submission
    dom_dec = ExpectedJaccardDecoder(DOMAINS, "No Material Harm").fit(oof_dom_st, [r["risk_domains"] for r in train_rows])
    drv_dec = ExpectedJaccardDecoder(DRIVERS, "No Material Risk").fit(oof_drv_st, [r["risk_drivers"] for r in train_rows])
    sev_cal = OrdinalSeverityCalibrator().fit(oof_sev_st, y_sev_train)
    pred_sev, pred_dom, pred_drv = sev_cal.predict(dev_sev_st), dom_dec.predict(dev_dom_st), drv_dec.predict(dev_drv_st)

    sub_rows = [
        {"example_id": r["example_id"], "risk_severity": int(s), "risk_domains": d, "risk_drivers": rv}
        for r, s, d, rv in zip(dev_rows, pred_sev, pred_dom, pred_drv)
    ]
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sub_rows)
    (args.out_dir / "predictions.jsonl").write_text(payload, encoding="utf-8")
    with zipfile.ZipFile(args.out_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))
    print(f"\nSaved {args.out_dir / 'submission.zip'} & exp08 OOF/Dev probability bundles.")


if __name__ == "__main__":
    main()
