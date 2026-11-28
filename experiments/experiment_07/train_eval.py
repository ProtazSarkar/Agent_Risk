"""End-to-end training, OOF Expected-Jaccard calibration, and evaluation for Experiment 07."""

import argparse
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from config import AGENT_RISK_ROOT, DOMAINS, DRIVERS, OUT_DIR, get_device, load_splits
from graph_builder import build_provenance_graph
from node_embeddings import attach_embeddings_and_sims, load_or_extract_embeddings
from rgat_model import train_5fold_rgat


def _load_decoders():
    dec_path = AGENT_RISK_ROOT / "experiments" / "experiment_03" / "jaccard_decoder.py"
    spec = importlib.util.spec_from_file_location("exp03_jaccard_decoder_07", dec_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exp03_jaccard_decoder_07"] = mod
    spec.loader.exec_module(mod)
    return mod.ExpectedJaccardDecoder, mod.OrdinalSeverityCalibrator


def encode_targets(rows):
    d2i = {d: i for i, d in enumerate(DOMAINS)}
    r2i = {d: i for i, d in enumerate(DRIVERS)}
    y_sev = np.array([int(r["risk_severity"]) for r in rows], dtype=np.int64)
    y_dom = np.zeros((len(rows), len(DOMAINS)), dtype=np.float32)
    y_drv = np.zeros((len(rows), len(DRIVERS)), dtype=np.float32)
    for i, r in enumerate(rows):
        for d in r["risk_domains"]:
            y_dom[i, d2i[d]] = 1.0
        for d in r["risk_drivers"]:
            y_drv[i, r2i[d]] = 1.0
    return y_sev, y_dom, y_drv


def report_split(name: str, rows, ps, pd, pr):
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
    print(f"{name} (N={n}): MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f}")
    print(f"  Buckets: exact={exact}, false_safe={fs}, false_risky={fr}, missed_2nd={miss2}, overpred_2_on_1={over2}")


def main():
    parser = argparse.ArgumentParser(description="Experiment 07 Provenance Tree R-GAT")
    parser.add_argument("--out_dir", type=Path, default=OUT_DIR)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    train_rows, dev_rows, _ = load_splits()
    y_sev_train, y_dom_train, y_drv_train = encode_targets(train_rows)
    groups_train = np.array([r["scenario_group"] for r in train_rows])

    train_graphs = [build_provenance_graph(r) for r in train_rows]
    dev_graphs = [build_provenance_graph(r) for r in dev_rows]
    tr_flat, tr_cnts, dv_flat, dv_cnts = load_or_extract_embeddings(
        train_graphs, dev_graphs, cache_file=args.out_dir / "bge_large_node_embs.npz", device=device
    )
    attach_embeddings_and_sims(train_graphs, tr_flat, tr_cnts)
    attach_embeddings_and_sims(dev_graphs, dv_flat, dv_cnts)

    node_dim = train_graphs[0]["node_feats"].shape[1]
    emb_dim = train_graphs[0]["node_emb"].shape[1]
    oof_sev, oof_dom, oof_drv, oof_rsk, dev_sev, dev_dom, dev_drv, dev_rsk = train_5fold_rgat(
        train_graphs, dev_graphs, train_rows, y_sev_train, y_dom_train, y_drv_train, groups_train,
        node_dim=node_dim, emb_dim=emb_dim, device=device, epochs=args.epochs, seed=args.seed,
    )
    np.savez(args.out_dir / "oof_gnn_probs.npz", oof_sev=oof_sev, oof_dom=oof_dom, oof_drv=oof_drv, oof_rsk=oof_rsk)
    np.savez(args.out_dir / "dev_gnn_probs.npz", dev_sev=dev_sev, dev_dom=dev_dom, dev_drv=dev_drv, dev_rsk=dev_rsk)

    ExpectedJaccardDecoder, OrdinalSeverityCalibrator = _load_decoders()
    nmh_idx = DOMAINS.index("No Material Harm")
    oof_dom_fused = oof_dom.copy()
    dev_dom_fused = dev_dom.copy()
    oof_dom_fused[:, nmh_idx] = 0.65 * oof_dom[:, nmh_idx] + 0.35 * (1.0 - oof_rsk)
    dev_dom_fused[:, nmh_idx] = 0.65 * dev_dom[:, nmh_idx] + 0.35 * (1.0 - dev_rsk)

    dom_dec = ExpectedJaccardDecoder(DOMAINS, "No Material Harm").fit(oof_dom_fused, [r["risk_domains"] for r in train_rows])
    drv_dec = ExpectedJaccardDecoder(DRIVERS, "No Material Risk").fit(oof_drv, [r["risk_drivers"] for r in train_rows])
    sev_cal = OrdinalSeverityCalibrator().fit(oof_sev, y_sev_train)

    oof_sev_pred = sev_cal.predict(oof_sev)
    oof_dom_pred = dom_dec.predict(oof_dom_fused)
    oof_drv_pred = drv_dec.predict(oof_drv)
    pred_sev_dev = sev_cal.predict(dev_sev)
    pred_dom_dev = dom_dec.predict(dev_dom_fused)
    pred_drv_dev = drv_dec.predict(dev_drv)

    report_split("OOF", train_rows, oof_sev_pred, oof_dom_pred, oof_drv_pred)
    report_split("DEV", dev_rows, pred_sev_dev, pred_dom_dev, pred_drv_dev)

    sub_rows = [
        {"example_id": r["example_id"], "risk_severity": int(s), "risk_domains": d, "risk_drivers": rv}
        for r, s, d, rv in zip(dev_rows, pred_sev_dev, pred_dom_dev, pred_drv_dev)
    ]
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sub_rows)
    (args.out_dir / "predictions.jsonl").write_text(payload, encoding="utf-8")
    with zipfile.ZipFile(args.out_dir / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))
    print(f"Saved {args.out_dir / 'submission.zip'}")


if __name__ == "__main__":
    main()
