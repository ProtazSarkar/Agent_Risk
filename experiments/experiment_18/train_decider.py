"""Experiment 18: Cross-Domain Multi-Branch Decider Model.

Implements the 4-branch architecture:
  input -> [fine_tuned bert (Exp03 + Tabular), gnn (GNN-7 + GNN-9 + Proto),
            nli (Exp11 + Exp15), bert model with label wise trained (Exp17)]
        -> Decider (observing ALL branches & ALL 11 domains simultaneously)
        -> final output (ExpectedJaccardDecoder + Hybrid best_08403 integration)

Evaluates strictly leak-free 5-fold Out-of-Fold (N=568) and Development (N=143),
including:
  1. Decider-LR  (Regularized Cross-Domain Logistic Decider)
  2. Decider-XGB (Shallow Regularized Cross-Domain XGBoost Decider)
  3. Decider-MLP (Residual Cross-Domain Neural Network w/ BCE + Soft-Jaccard Loss)
  4. Decider-Ens (Blended Multi-Branch Decider)
  5. Strict Ablation WITH vs WITHOUT Exp17 BERT-600
  6. Per-domain check on Privacy / Security / Financial + Hybrid 0.8508 check.
"""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

EXP18_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP18_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
EXP17_OUT = ROOT_DIR / "experiments" / "experiment_17" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP18_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    return np.log(xc / (1.0 - xc)).astype(np.float32)


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_line(label: str, gt: List[List[str]], pr: List[List[str]], nmh: str, priv: str, sec: str) -> str:
    n = len(gt)
    j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))
    ex = sum(set(g) == set(p) for g, p in zip(gt, pr))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(gt, pr))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(gt, pr))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(gt, pr))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(gt, pr))
    sw = n - ex - fs - fr - m2 - o2
    fp = sum((priv in p) and (priv not in g) for g, p in zip(gt, pr))
    ms = sum((sec in g) and (sec not in p) for g, p in zip(gt, pr))
    return f"  {label:44s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FalsePriv={fp:2d} MissSec={ms:2d}"


def _top2_risky(p: np.ndarray, nmh_idx: int) -> Tuple[np.ndarray, np.ndarray]:
    risk_cols = [i for i in range(p.shape[1]) if i != nmh_idx]
    rs = np.sort(p[:, risk_cols], axis=1)
    return rs[:, -1], rs[:, -2]


def _col_ranks(p: np.ndarray, nmh_idx: int) -> np.ndarray:
    risk_cols = [i for i in range(p.shape[1]) if i != nmh_idx]
    sub = p[:, risk_cols]
    ranks = np.zeros_like(p, dtype=np.float32)
    order = np.argsort(-sub, axis=1)
    for r in range(len(p)):
        for rk, col_pos in enumerate(order[r]):
            ranks[r, risk_cols[col_pos]] = float(rk) / max(1, len(risk_cols) - 1)
        ranks[r, nmh_idx] = 1.0 - float(p[r, nmh_idx])
    return ranks


def build_feature_tensors(
    branches: Dict[str, np.ndarray],
    sev: np.ndarray,
    harm: List[str],
    include_exp17: bool = True,
) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
    """Builds global cross-domain vector + per-domain feature matrix + anchor logits."""
    nmh_idx = harm.index("No Material Harm")
    priv_idx = harm.index("Privacy / Confidentiality")
    sec_idx = harm.index("Security / System Integrity")
    fin_idx = harm.index("Financial / Assets")
    phys_idx = harm.index("Physical / Health")
    oper_idx = harm.index("Operational / Service")

    key_cols = [nmh_idx, priv_idx, sec_idx, fin_idx, phys_idx, oper_idx]
    b4 = branches["base4"]
    mb = branches["exp03_mb"]
    tab = branches["tab"]
    g7 = branches["gnn7"]
    g9 = branches["gnn9"]
    proto = branches["proto"]
    n11 = branches["nli11"]
    n15 = branches["nli15"]
    e17 = branches["exp17"]

    # Anchor logits: Base4 slightly stabilized + NLI15 + GNN9
    anchor_probs = 0.72 * b4 + 0.14 * n15 + 0.08 * n11 + 0.06 * g9
    anchor_logits = logit(anchor_probs)

    b_list = [b4, mb, tab, g7, g9, proto, n11, n15]
    if include_exp17:
        b_list.append(e17)

    # Row-level cross-domain features (used by Residual MLP & global splits)
    mb_r1, mb_r2 = _top2_risky(mb, nmh_idx)
    b4_r1, b4_r2 = _top2_risky(b4, nmh_idx)
    n15_r1, n15_r2 = _top2_risky(n15, nmh_idx)
    ctx_parts = [
        logit(mb[:, key_cols]),
        logit(g9[:, key_cols]),
        logit(n15[:, key_cols]),
        logit(b4[:, key_cols]),
        np.column_stack([
            mb[:, priv_idx] - mb[:, sec_idx],
            n15[:, priv_idx] - n15[:, sec_idx],
            g9[:, priv_idx] - g9[:, sec_idx],
            mb[:, priv_idx] - mb[:, fin_idx],
            mb_r1, mb_r2, mb_r1 - mb_r2,
            b4_r1, b4_r2, b4_r1 - b4_r2,
            n15_r1, n15_r2,
            sev.astype(np.float32) / 4.0,
        ]),
    ]
    if include_exp17:
        e17_r1, e17_r2 = _top2_risky(e17, nmh_idx)
        ctx_parts.extend([
            logit(e17[:, key_cols]),
            np.column_stack([
                e17[:, priv_idx] - e17[:, sec_idx],
                e17[:, priv_idx] - mb[:, priv_idx],
                e17[:, sec_idx] - mb[:, sec_idx],
                e17[:, fin_idx] - mb[:, fin_idx],
                e17[:, nmh_idx] - mb[:, nmh_idx],
                e17[:, priv_idx] - n15[:, priv_idx],
                e17[:, sec_idx] - n15[:, sec_idx],
                e17[:, priv_idx] * (1.0 - mb[:, priv_idx]),
                e17[:, sec_idx] * mb[:, sec_idx],
                e17_r1, e17_r2,
            ]),
        ])
    row_ctx = np.hstack(ctx_parts).astype(np.float32)

    # Full flat tensor for MLP: all stacked logits + row_ctx
    mlp_flat = np.hstack([logit(b) for b in b_list] + [row_ctx]).astype(np.float32)

    # Ranks for per-domain features
    r_b4 = _col_ranks(b4, nmh_idx)
    r_mb = _col_ranks(mb, nmh_idx)
    r_n15 = _col_ranks(n15, nmh_idx)
    r_g9 = _col_ranks(g9, nmh_idx)
    r_e17 = _col_ranks(e17, nmh_idx) if include_exp17 else None

    per_dom_X: List[np.ndarray] = []
    for c in range(len(harm)):
        col_logits = np.column_stack([logit(b[:, c]) for b in b_list])
        col_probs = np.column_stack([b[:, c] for b in b_list])
        mean_p = np.mean(col_probs, axis=1, keepdims=True)
        std_p = np.std(col_probs, axis=1, keepdims=True)
        diffs = [
            (n15[:, c] - mb[:, c])[:, None],
            (g9[:, c] - mb[:, c])[:, None],
            (b4[:, c] - b4_r1)[:, None],
            r_b4[:, c : c + 1],
            r_mb[:, c : c + 1],
            r_n15[:, c : c + 1],
            r_g9[:, c : c + 1],
        ]
        if include_exp17:
            diffs.extend([
                (e17[:, c] - mb[:, c])[:, None],
                (e17[:, c] - b4[:, c])[:, None],
                (e17[:, c] - n15[:, c])[:, None],
                r_e17[:, c : c + 1],
            ])
        Xc = np.hstack([col_logits, mean_p, std_p] + diffs + [row_ctx]).astype(np.float32)
        per_dom_X.append(Xc)

    return mlp_flat, per_dom_X, anchor_logits


class CrossDomainResidualDecider(nn.Module):
    """Neural cross-domain Decider predicting bounded residual logits on top of anchor logits."""

    def __init__(self, in_dim: int, num_domains: int = 11, hidden: int = 96, drop: float = 0.40):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden // 2, num_domains),
        )
        # Near-zero final init so model starts smoothly at anchor_logits
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.res_scale = nn.Parameter(torch.full((1, num_domains), 0.75))

    def forward(self, x: torch.Tensor, anchor_logits: torch.Tensor) -> torch.Tensor:
        delta = self.net(self.norm(x))
        return anchor_logits + self.res_scale * torch.tanh(delta)


def soft_jaccard_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=1)
    union = (probs + targets - probs * targets).sum(dim=1) + 1e-6
    return 1.0 - (inter / union).mean()


def train_mlp_fold(
    X_tr: np.ndarray,
    anc_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_ev: List[np.ndarray],
    anc_ev: List[np.ndarray],
    seed: int,
    steps: int = 110,
) -> List[np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-3)
    X_tr_n = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    anc_tr_t = torch.tensor(anc_tr, dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)

    model = CrossDomainResidualDecider(in_dim=X_tr.shape[1], num_domains=Y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=8e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    model.train()
    for _ in range(steps):
        # Light Gaussian jitter regularization on meta features
        noise = 0.06 * torch.randn_like(X_tr_n)
        out = model(X_tr_n + noise, anc_tr_t)
        l_bce = F.binary_cross_entropy_with_logits(out, Y_tr_t)
        l_jac = soft_jaccard_loss(out, Y_tr_t)
        loss = 0.65 * l_bce + 0.35 * l_jac
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for Xe, ae in zip(X_ev, anc_ev):
            Xn = torch.tensor((Xe - mu) / sd, dtype=torch.float32)
            at = torch.tensor(ae, dtype=torch.float32)
            preds.append(torch.sigmoid(model(Xn, at)).numpy().astype(np.float32))
    return preds


def run_experiment(
    name: str,
    branches_tr: Dict[str, np.ndarray],
    branches_dv: Dict[str, np.ndarray],
    sev_tr: np.ndarray,
    sev_dv: np.ndarray,
    Y_tr: np.ndarray,
    Y_dv: np.ndarray,
    true_tr: List[List[str]],
    true_dv: List[List[str]],
    splits: List[Tuple[np.ndarray, np.ndarray]],
    harm: List[str],
    jdec,
    include_exp17: bool,
) -> Dict[str, np.ndarray]:
    print(f"\n=========================================================================")
    print(f"RUNNING {name} (include_exp17={include_exp17})")
    print(f"=========================================================================")
    mlp_tr, domX_tr, anc_tr = build_feature_tensors(branches_tr, sev_tr, harm, include_exp17=include_exp17)
    mlp_dv, domX_dv, anc_dv = build_feature_tensors(branches_dv, sev_dv, harm, include_exp17=include_exp17)

    n_tr, n_dom = Y_tr.shape
    n_dv = Y_dv.shape[0]
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"

    oof_lr = np.zeros((n_tr, n_dom), dtype=np.float32)
    oof_xgb = np.zeros((n_tr, n_dom), dtype=np.float32)
    oof_mlp = np.zeros((n_tr, n_dom), dtype=np.float32)

    dv_lr_f = np.zeros((len(splits), n_dv, n_dom), dtype=np.float32)
    dv_xgb_f = np.zeros((len(splits), n_dv, n_dom), dtype=np.float32)
    dv_mlp_f = np.zeros((len(splits), n_dv, n_dom), dtype=np.float32)

    for f, (tr_i, va_i) in enumerate(splits):
        # 1. Cross-Domain Residual Neural MLP (multi-seed average for variance stability)
        p_va_seeds, p_dv_seeds = [], []
        for s_off in range(3):
            p_va_s, p_dv_s = train_mlp_fold(
                mlp_tr[tr_i], anc_tr[tr_i], Y_tr[tr_i],
                [mlp_tr[va_i], mlp_dv], [anc_tr[va_i], anc_dv],
                seed=7000 + f * 10 + s_off,
            )
            p_va_seeds.append(p_va_s)
            p_dv_seeds.append(p_dv_s)
        oof_mlp[va_i] = np.mean(p_va_seeds, axis=0)
        dv_mlp_f[f] = np.mean(p_dv_seeds, axis=0)

        # 2. Cross-Domain Regularized Logistic Regression & 3. Shallow XGBoost per domain
        for c in range(n_dom):
            Xc = domX_tr[c]
            Xdc = domX_dv[c]
            yc = Y_tr[tr_i, c]
            if yc.min() == yc.max():
                oof_lr[va_i, c] = float(yc[0])
                dv_lr_f[f, :, c] = float(yc[0])
                oof_xgb[va_i, c] = float(yc[0])
                dv_xgb_f[f, :, c] = float(yc[0])
                continue

            scaler = StandardScaler()
            Xtr_s = scaler.fit_transform(Xc[tr_i])
            Xva_s = scaler.transform(Xc[va_i])
            Xdv_s = scaler.transform(Xdc)
            clf_lr = LogisticRegression(C=0.05, max_iter=1000)
            clf_lr.fit(Xtr_s, yc)
            oof_lr[va_i, c] = clf_lr.predict_proba(Xva_s)[:, 1]
            dv_lr_f[f, :, c] = clf_lr.predict_proba(Xdv_s)[:, 1]

            # XGBoost works well on core columns; regularize heavily for ~454 rows
            pos_cnt = float(yc.sum())
            neg_cnt = float(len(yc) - pos_cnt)
            spw = min(2.5, max(1.0, neg_cnt / max(1.0, pos_cnt)))
            clf_xgb = XGBClassifier(
                n_estimators=90,
                max_depth=2,
                learning_rate=0.04,
                subsample=0.75,
                colsample_bytree=0.55,
                reg_lambda=12.0,
                reg_alpha=1.5,
                min_child_weight=5,
                scale_pos_weight=spw,
                eval_metric="logloss",
                random_state=42 + f * 20 + c,
                n_jobs=2,
            )
            clf_xgb.fit(Xc[tr_i], yc)
            oof_xgb[va_i, c] = clf_xgb.predict_proba(Xc[va_i])[:, 1]
            dv_xgb_f[f, :, c] = clf_xgb.predict_proba(Xdc)[:, 1]

    dev_lr = np.mean(dv_lr_f, axis=0)
    dev_xgb = np.mean(dv_xgb_f, axis=0)
    dev_mlp = np.mean(dv_mlp_f, axis=0)

    oof_ens = 0.45 * oof_mlp + 0.35 * oof_lr + 0.20 * oof_xgb
    dev_ens = 0.45 * dev_mlp + 0.35 * dev_lr + 0.20 * dev_xgb

    # Anchor blend (preserving .84 local calibration + Cross-Domain Decider)
    oof_blend = 0.50 * branches_tr["base4"] + 0.50 * oof_ens
    dev_blend = 0.50 * branches_dv["base4"] + 0.50 * dev_ens

    def decode_strict_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(n_tr)]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(harm, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    models = [
        ("Decider-LR  (Cross-Domain L2)", oof_lr, dev_lr),
        ("Decider-XGB (Cross-Domain GBDT)", oof_xgb, dev_xgb),
        ("Decider-MLP (Residual Neural Net)", oof_mlp, dev_mlp),
        ("Decider-Ens (45 MLP + 35 LR + 20 XGB)", oof_ens, dev_ens),
        ("Base4+Decider-Ens (50/50 Anchor)", oof_blend, dev_blend),
    ]

    print("\n  --- STRICT NESTED 5-FOLD OUT-OF-FOLD (N=568, Pure Local Zero-API) ---")
    for lbl, om, _ in models:
        pr_o = decode_strict_oof(om)
        print(stats_line(lbl, true_tr, pr_o, NMH, PRIV, SEC))

    print("\n  --- HELD-OUT DEVELOPMENT (N=143, Pure Local Zero-API, Decoder fit on OOF-568) ---")
    for lbl, om, dm in models:
        dec_full = jdec.ExpectedJaccardDecoder(harm, NMH).fit(om, true_tr)
        pr_d = dec_full.predict(dm)
        print(stats_line(lbl, true_dv, pr_d, NMH, PRIV, SEC))

    return {
        "oof_lr": oof_lr, "dev_lr": dev_lr,
        "oof_xgb": oof_xgb, "dev_xgb": dev_xgb,
        "oof_mlp": oof_mlp, "dev_mlp": dev_mlp,
        "oof_ens": oof_ens, "dev_ens": dev_ens,
        "oof_blend": oof_blend, "dev_blend": dev_blend,
    }


def main() -> None:
    t0 = time.time()
    dp = _load_isolated("exp03_dp_18", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_tr, _ = dp.encode_labels(train_ex)
    _, Y_dv, _ = dp.encode_labels(dev_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e03 = np.load(EXP07_OUT / "exp03_probs_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15 = np.load(EXP15_OUT / "exp15_opt1_5fold_oof_dev.npz")
    e17 = np.load(EXP17_OUT / "exp17_bert600_5fold_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    FIN = "Financial / Assets"
    nmh_idx = HARM.index(NMH)

    branches_tr = {
        "base4": sig["oof_4src"],
        "exp03_mb": e03["oof_mb_dom"],
        "tab": sig["oof_tab_dom"],
        "gnn7": sig["oof_g7_dom"],
        "gnn9": sig["oof_g9_dom"],
        "proto": sig["oof_proto"],
        "nli11": e11["oof_nli"],
        "nli15": e15["oof_nli"],
        "exp17": e17["oof_dom"],
    }
    branches_dv = {
        "base4": sig["dev_4src"],
        "exp03_mb": e03["dev_mb_dom"],
        "tab": sig["dev_tab_dom"],
        "gnn7": sig["dev_g7_dom"],
        "gnn9": sig["dev_g9_dom"],
        "proto": sig["dev_proto"],
        "nli11": e11["dev_nli"],
        "nli15": e15["dev_nli"],
        "exp17": e17["dev_dom"],
    }

    # Reference baselines
    print("=== REFERENCE BASELINES ===")
    def decode_strict_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    print(stats_line("OOF Base 4-Source Local (.84 base)", true_tr, decode_strict_oof(sig["oof_4src"]), NMH, PRIV, SEC))
    print(stats_line("DEV Base 4-Source Local (bundle dec)", true_dv, bundle["dec_2a"].predict(sig["dev_4src"]), NMH, PRIV, SEC))

    res_no17 = run_experiment(
        "ABLATION WITHOUT EXP17", branches_tr, branches_dv,
        sig["oof_sev_blend"], sig["dev_sev_blend"],
        Y_tr, Y_dv, true_tr, true_dv, splits, HARM, jdec, include_exp17=False,
    )
    res_full = run_experiment(
        "FULL 4-BRANCH DECIDER (WITH EXP17 BERT-600)", branches_tr, branches_dv,
        sig["oof_sev_blend"], sig["dev_sev_blend"],
        Y_tr, Y_dv, true_tr, true_dv, splits, HARM, jdec, include_exp17=True,
    )

    # Save Decider predictions
    np.savez_compressed(OUT_DIR / "exp18_decider_oof_dev.npz", **{f"full_{k}": v for k, v in res_full.items()}, **{f"no17_{k}": v for k, v in res_no17.items()})

    # Check Privacy, Security, Financial F1 & AUC for Full Decider-Ens vs Base 4-Source
    print("\n=== PRIVACY / SECURITY / FINANCIAL COMPARISON ON DEVELOPMENT (N=143) ===")
    dec_base = bundle["dec_2a"]
    pr_base = dec_base.predict(sig["dev_4src"])

    for tag, om, dm in [
        ("Decider-MLP (with Exp17)", res_full["oof_mlp"], res_full["dev_mlp"]),
        ("Decider-Ens (with Exp17)", res_full["oof_ens"], res_full["dev_ens"]),
        ("Base4+Decider-Ens (with Exp17)", res_full["oof_blend"], res_full["dev_blend"]),
    ]:
        dec_t = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        pr_t = dec_t.predict(dm)
        print(f"  -- {tag} vs Base 4-Source --")
        for d in [PRIV, SEC, FIN, NMH]:
            c = HARM.index(d)
            yt = Y_dv[:, c].astype(int)
            auc_b = roc_auc_score(yt, sig["dev_4src"][:, c])
            auc_t = roc_auc_score(yt, dm[:, c])
            y_pb = np.array([1 if d in p else 0 for p in pr_base])
            y_pt = np.array([1 if d in p else 0 for p in pr_t])
            _, _, fb, _ = precision_recall_fscore_support(yt, y_pb, average="binary", zero_division=0)
            pt, rt, ft, _ = precision_recall_fscore_support(yt, y_pt, average="binary", zero_division=0)
            print(f"    {d:28s}: AUC {auc_b:.4f} -> {auc_t:.4f} ({auc_t-auc_b:+.4f}) | Decoded F1 {fb:.3f} -> {ft:.3f} (P={pt:.3f}, R={rt:.3f})")

    # Hybrid best_08403 + Cached Groq + Qwen integration check on Dev (143)
    print("\n=== HYBRID PIPELINE (best_08403 CACHED GROQ+QWEN + DECIDER) ON DEV (N=143) ===")
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    def run_hybrid_dev(loc_dv: np.ndarray, dec_obj) -> List[List[str]]:
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = dec_obj.predict(dp_p)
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

    # Reference 0.8403 and 0.8508
    def sigm(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    cand23_11 = sig["dev_4src"].copy()
    vn11 = sigm(logit(e11["dev_nli"]) - 1.2)
    for r in range(len(cand23_11)):
        if cand23_11[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: cand23_11[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and cand23_11[r, c] >= 0.10:
                    cand23_11[r, c] = 0.80 * cand23_11[r, c] + 0.20 * vn11[r, c]

    print(stats_line("Ref best_08403 (Base4 + Groq/Qwen)", true_dv, run_hybrid_dev(sig["dev_4src"], bundle["dec_2a"]), NMH, PRIV, SEC))
    print(stats_line("Ref Locked 0.8508 (cand23 + Groq/Qwen)", true_dv, run_hybrid_dev(cand23_11, bundle["dec_2a"]), NMH, PRIV, SEC))

    for tag, dm in [
        ("Hybrid w/ Decider-MLP (bundle dec)", res_full["dev_mlp"]),
        ("Hybrid w/ Decider-Ens (bundle dec)", res_full["dev_ens"]),
        ("Hybrid w/ Base4+Decider-Ens (bundle)", res_full["dev_blend"]),
        ("Hybrid w/ Base4+Decider-MLP (bundle)", 0.5 * sig["dev_4src"] + 0.5 * res_full["dev_mlp"]),
    ]:
        print(stats_line(tag, true_dv, run_hybrid_dev(dm, bundle["dec_2a"]), NMH, PRIV, SEC))

    print(f"\nCompleted Experiment 18 Decider evaluation in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
