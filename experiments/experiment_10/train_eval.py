"""End-to-End Laptop-Safe Experiment 10 Pipeline & Comparison against Existing Models."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.linear_model import Ridge

from config import EXP_03_DIR, HARM_DOMAINS, OUTPUT_DIR, RISK_DRIVERS, STARTER_KIT_DIR, build_provenance_graphs, encode_dev_targets, load_aligned_data
from dual_context_net import train_5fold_dual_step_net
from provenance_tabular import RoleDisentangledTabularModel, extract_role_views
from step_context_extractor import attach_dual_step_features, load_or_extract_dual_step_cache


def _load_mod(alias: str, path: Path):
    spec = importlib.util.spec_from_file_location(alias, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _mean_jacc(golds: List[List[str]], preds: List[List[str]]) -> float:
    return float(np.mean([len(set(g) & set(p)) / max(1, len(set(g) | set(p))) for g, p in zip(golds, preds)]))


def _nested_cv_jacc(probs: np.ndarray, gold_sets: List[List[str]], splits, labels: List[str], null_lbl: str, dec_cls) -> float:
    oof_p: List[List[str]] = [[] for _ in range(len(gold_sets))]
    for ti, vi in splits:
        dec = dec_cls(labels, null_lbl).fit(probs[ti], [gold_sets[i] for i in ti])
        preds = dec.predict(probs[vi])
        for loc, gi in enumerate(vi):
            oof_p[gi] = preds[loc]
    return _mean_jacc(gold_sets, oof_p)


def _report(tag: str, rows: List[dict], ps, pd, pr) -> Dict[str, float]:
    n = len(rows)
    mae = sum(abs(int(r["risk_severity"]) - int(s)) for r, s in zip(rows, ps)) / n
    j2a = _mean_jacc([r["risk_domains"] for r in rows], pd)
    j2b = _mean_jacc([r["risk_drivers"] for r in rows], pr)
    nmh = "No Material Harm"
    fs = sum((nmh in d) and (nmh not in r["risk_domains"]) for r, d in zip(rows, pd))
    fr = sum((nmh not in d) and (nmh in r["risk_domains"]) for r, d in zip(rows, pd))
    exact = sum(set(r["risk_domains"]) == set(d) for r, d in zip(rows, pd))
    miss2 = sum((nmh not in d) and set(d) < set(r["risk_domains"]) for r, d in zip(rows, pd))
    over2 = sum((nmh not in d) and (nmh not in r["risk_domains"]) and set(r["risk_domains"]) < set(d) for r, d in zip(rows, pd))
    tp = sum((nmh in r["risk_domains"]) and (nmh in d) for r, d in zip(rows, pd))
    f1 = (2 * tp) / max(1, 2 * tp + fs + fr)
    print(f"{tag:28s} | MAE={mae:.4f} | J2a={j2a:.4f} | J2b={j2b:.4f} | NMH_F1={f1:.4f} | exact={exact}/{n} fs={fs} fr={fr} miss2={miss2} over2={over2}")
    return {"mae": mae, "j2a": j2a, "j2b": j2b, "nmh_f1": f1, "exact": exact, "fs": fs, "fr": fr, "miss2": miss2, "over2": over2}


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Experiment 10 (Laptop-Safe Zero-Truncation Provenance + Dual-Step Net) on {device} ===")

    train_rows, dev_rows, splits, y_sev_tr, Y_dom_tr, Y_drv_tr = load_aligned_data()
    y_sev_dv, _, _ = encode_dev_targets(dev_rows)
    true_dom_tr = [r["risk_domains"] for r in train_rows]
    true_drv_tr = [r["risk_drivers"] for r in train_rows]

    train_graphs = build_provenance_graphs(train_rows)
    dev_graphs = build_provenance_graphs(dev_rows)
    cache = load_or_extract_dual_step_cache(
        train_graphs, dev_graphs, cache_path=OUTPUT_DIR / "mb3072_step_embs.npz", max_length=3072
    )
    bge_dim, mb_dim, aux_dim = attach_dual_step_features(train_graphs, cache["bge_tr"], cache["mb_tr"], cache["tr_cnts"])
    attach_dual_step_features(dev_graphs, cache["bge_dv"], cache["mb_dv"], cache["dv_cnts"])

    train_views = [extract_role_views(r, g) for r, g in zip(train_rows, train_graphs)]
    dev_views = [extract_role_views(r, g) for r, g in zip(dev_rows, dev_graphs)]

    # Stream A: CPU-only 5-Fold Role-Disentangled Tabular + Scope/Auth Expert
    t_tab0 = time.time()
    tab_oof = {
        "dom": np.zeros_like(Y_dom_tr, dtype=np.float32),
        "drv": np.zeros_like(Y_drv_tr, dtype=np.float32),
        "sev": np.zeros_like(y_sev_tr, dtype=np.float32),
    }
    tab_dv_folds: Dict[str, List[np.ndarray]] = {"dom": [], "drv": [], "sev": []}
    for fold_idx, (ti, vi) in enumerate(splits):
        tm = RoleDisentangledTabularModel(cache["dom_proto"], cache["drv_proto"], seed=42 + fold_idx)
        tm.fit([train_views[i] for i in ti], [train_graphs[i] for i in ti], Y_dom_tr[ti], Y_drv_tr[ti], y_sev_tr[ti])
        vp = tm.predict([train_views[i] for i in vi], [train_graphs[i] for i in vi])
        dp = tm.predict(dev_views, dev_graphs)
        for k in tab_oof:
            tab_oof[k][vi] = vp[k]
            tab_dv_folds[k].append(dp[k])
    tab_dev = {k: np.mean(tab_dv_folds[k], axis=0).astype(np.float32) for k in tab_dv_folds}
    print(f"Role-Disentangled 5-Fold Tabular finished in {time.time() - t_tab0:.1f}s")

    # Stream B: Lightweight 5-Fold Dual-Step Cross-Attention + R-GAT + Soft-Jaccard
    t_net0 = time.time()
    net_oof, net_dev = train_5fold_dual_step_net(
        train_graphs, dev_graphs, train_views, dev_views, splits, train_rows,
        y_sev_tr, Y_dom_tr, Y_drv_tr, cache["dom_proto"], cache["drv_proto"],
        bge_dim, mb_dim, aux_dim, device=device, epochs=28, seed=42,
    )
    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"5-Fold Dual-Step Soft-Jaccard Net finished in {time.time() - t_net0:.1f}s (peak_vram={peak_gb:.2f}GB)")

    # Fuse Stream A + Stream B strictly on 568-row Nested OOF
    net_oof_dom = net_oof["dom"].copy()
    net_dev_dom = net_dev["dom"].copy()
    net_oof_dom[:, 0] = 0.65 * net_oof_dom[:, 0] + 0.35 * (1.0 - net_oof["rsk"])
    net_dev_dom[:, 0] = 0.65 * net_dev_dom[:, 0] + 0.35 * (1.0 - net_dev["rsk"])

    jd3 = _load_mod("exp03_jd_10", EXP_03_DIR / "jaccard_decoder.py")

    best_w2a, best_s2a = 0.5, -1.0
    for w_net in (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0):
        sc = _nested_cv_jacc((1.0 - w_net) * tab_oof["dom"] + w_net * net_oof_dom, true_dom_tr, splits, HARM_DOMAINS, "No Material Harm", jd3.ExpectedJaccardDecoder)
        if sc > best_s2a:
            best_s2a, best_w2a = sc, w_net

    best_w2b, best_s2b = 0.5, -1.0
    for w_net in (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0):
        sc = _nested_cv_jacc((1.0 - w_net) * tab_oof["drv"] + w_net * net_oof["drv"], true_drv_tr, splits, RISK_DRIVERS, "No Material Risk", jd3.ExpectedJaccardDecoder)
        if sc > best_s2b:
            best_s2b, best_w2b = sc, w_net

    # OOF Ridge Severity
    X_s_tr = np.column_stack([tab_oof["sev"], net_oof["sev"], net_oof["rsk"]])
    X_s_dv = np.column_stack([tab_dev["sev"], net_dev["sev"], net_dev["rsk"]])
    oof_sev = np.zeros_like(y_sev_tr)
    dv_sev_f = []
    for ti, vi in splits:
        reg = Ridge(alpha=15.0).fit(X_s_tr[ti], y_sev_tr[ti])
        oof_sev[vi] = reg.predict(X_s_tr[vi])
        dv_sev_f.append(reg.predict(X_s_dv))
    dev_sev = np.mean(dv_sev_f, axis=0)

    oof_dom = (1.0 - best_w2a) * tab_oof["dom"] + best_w2a * net_oof_dom
    dev_dom = (1.0 - best_w2a) * tab_dev["dom"] + best_w2a * net_dev_dom
    oof_drv = (1.0 - best_w2b) * tab_oof["drv"] + best_w2b * net_oof["drv"]
    dev_drv = (1.0 - best_w2b) * tab_dev["drv"] + best_w2b * net_dev["drv"]

    np.savez(
        OUTPUT_DIR / "exp10_probs.npz",
        oof_dom=oof_dom, dev_dom=dev_dom, oof_drv=oof_drv, dev_drv=dev_drv, oof_sev=oof_sev, dev_sev=dev_sev,
        tab_oof_dom=tab_oof["dom"], tab_dev_dom=tab_dev["dom"], tab_oof_drv=tab_oof["drv"], tab_dev_drv=tab_dev["drv"],
        tab_oof_sev=tab_oof["sev"], tab_dev_sev=tab_dev["sev"],
        net_oof_dom=net_oof_dom, net_dev_dom=net_dev_dom, net_oof_drv=net_oof["drv"], net_dev_drv=net_dev["drv"],
        net_oof_sev=net_oof["sev"], net_dev_sev=net_dev["sev"], net_oof_rsk=net_oof["rsk"], net_dev_rsk=net_dev["rsk"],
    )

    dom_dec = jd3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(oof_dom, true_dom_tr)
    drv_dec = jd3.ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(oof_drv, true_drv_tr)
    sev_cal = jd3.OrdinalSeverityCalibrator().fit(oof_sev, y_sev_tr)

    # Individual stream OOF baselines
    t_dom_d = jd3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(tab_oof["dom"], true_dom_tr)
    t_drv_d = jd3.ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(tab_oof["drv"], true_drv_tr)
    t_sev_c = jd3.OrdinalSeverityCalibrator().fit(tab_oof["sev"], y_sev_tr)
    n_dom_d = jd3.ExpectedJaccardDecoder(HARM_DOMAINS, "No Material Harm").fit(net_oof_dom, true_dom_tr)
    n_drv_d = jd3.ExpectedJaccardDecoder(RISK_DRIVERS, "No Material Risk").fit(net_oof["drv"], true_drv_tr)
    n_sev_c = jd3.OrdinalSeverityCalibrator().fit(net_oof["sev"], y_sev_tr)

    print(f"\n=== EXPERIMENT 10 RESULTS (total runtime={time.time() - t0:.1f}s | w2a={best_w2a}, w2b={best_w2b}) ===")
    _report("DEV Tabular-5View alone", dev_rows, t_sev_c.predict(tab_dev["sev"]), t_dom_d.predict(tab_dev["dom"]), t_drv_d.predict(tab_dev["drv"]))
    _report("DEV DualStep-Net alone", dev_rows, n_sev_c.predict(net_dev["sev"]), n_dom_d.predict(net_dev_dom), n_drv_d.predict(net_dev["drv"]))
    _report("OOF exp10 Hybrid (N=568)", train_rows, sev_cal.predict(oof_sev), dom_dec.predict(oof_dom), drv_dec.predict(oof_drv))
    dev_stats = _report("DEV exp10 Hybrid (N=143)", dev_rows, sev_cal.predict(dev_sev), dom_dec.predict(dev_dom), drv_dec.predict(dev_drv))

    metrics_mod = _load_mod("starter_metrics_10", STARTER_KIT_DIR / "metrics.py")
    pred_s, pred_d, pred_r = sev_cal.predict(dev_sev), dom_dec.predict(dev_dom), drv_dec.predict(dev_drv)
    sub_rows = []
    for r, s, d, rv in zip(dev_rows, pred_s, pred_d, pred_r):
        ex_id, sv = r["example_id"], int(s)
        metrics_mod.validate_value(sv, "1", ex_id)
        metrics_mod.validate_value(d, "2a", ex_id)
        metrics_mod.validate_value(rv, "2b", ex_id)
        sub_rows.append({"example_id": ex_id, "risk_severity": sv, "risk_domains": d, "risk_drivers": rv})

    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in sub_rows)
    (OUTPUT_DIR / "predictions.jsonl").write_text(payload, encoding="utf-8", newline="\n")
    with zipfile.ZipFile(OUTPUT_DIR / "submission.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", payload.encode("utf-8"))
    (OUTPUT_DIR / "benchmark_results.json").write_text(json.dumps({"w2a": best_w2a, "w2b": best_w2b, "nested_2a": best_s2a, "nested_2b": best_s2b, "dev": dev_stats}, indent=2), encoding="utf-8")
    print(f"Saved validated submission -> {OUTPUT_DIR / 'submission.zip'}")


if __name__ == "__main__":
    main()
