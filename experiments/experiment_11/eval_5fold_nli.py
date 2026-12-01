"""Evaluates full 5-fold (0..4) FT-NLI on 568 OOF & Dev, plus OOF-only Layer-2 meta-revalidators."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_5f", EXP03_DIR / "data_prep.py")
    dp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dp)
    if "exp03_jaccard_decoder" not in sys.modules:
        sj = importlib.util.spec_from_file_location("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py")
        jd = importlib.util.module_from_spec(sj)
        sys.modules["exp03_jaccard_decoder"] = jd
        sj.loader.exec_module(jd)
    return dp


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def score_2a(true_sets, pred_sets, nmh: str) -> dict:
    n = len(true_sets)
    j = float(np.mean([jacc(g, p) for g, p in zip(true_sets, pred_sets)]))
    ex = sum(set(g) == set(p) for g, p in zip(true_sets, pred_sets))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_sets, pred_sets))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_sets, pred_sets))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_sets, pred_sets))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_sets, pred_sets))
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


class ResidualLayer2NN(nn.Module):
    """Residual Meta-Revalidator correcting base logit(4src) using NLI, 4src, MB, G7, G9, and non-refusal context."""

    def __init__(self, in_dim: int, n_cls: int = 11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(32, n_cls),
        )
        self.alpha = nn.Parameter(torch.full((n_cls,), 0.85))
        self.delta_scale = nn.Parameter(torch.tensor(0.8))

    def forward(self, base_logits: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(self.net(feats)) * self.delta_scale
        return self.alpha * base_logits + (1.0 - self.alpha) * feats[:, : base_logits.shape[1]] + delta


def run_layer2_dev(loc_dv: np.ndarray, sig, bundle, dev_ex, HARM: List[str], nmh: str, nmh_idx: int):
    hp = bundle["hyperparams"]
    dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3_dev = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3_dev < hp["veto_tau"]) & dv_nonref
    dom_probs[veto, nmh_idx] = np.minimum(dom_probs[veto, nmh_idx], loc_dv[veto, nmh_idx])
    raw = bundle["dec_2a"].predict(dom_probs)
    out = []
    for i, pr in enumerate(raw):
        if len(pr) == 2 and nmh not in pr:
            ord_d = sorted([(d, float(dom_probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            s_idx = HARM.index(ord_d[1][0])
            if max(float(loc_dv[i, s_idx]), float(sig["dev_g9_dom"][i, s_idx])) < hp["sec_loc_min"]:
                out.append([ord_d[0][0]])
                continue
        out.append(pr)
    return out


def main() -> None:
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_dv, Y_dom_dv, _ = dp.encode_labels(dev_ex)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_dom_tr = [e.risk_domains for e in train_ex]
    true_dom_dv = [e.risk_domains for e in dev_ex]
    true_drv_dv = [e.risk_drivers for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]

    # Stitch full 5-fold (568) FT-NLI OOF & Dev
    oof_nli = np.zeros((len(train_ex), len(HARM)), dtype=np.float32)
    dev_folds = []
    f0_o = np.load(OUT_DIR / "fold0_pilot_probs.npz")
    f0_d = np.load(OUT_DIR / "dev_nli_fold0_probs.npz")
    oof_nli[f0_o["va_idx"]] = f0_o["va_probs"]
    dev_folds.append(f0_d["dv_nli"])
    for k in (1, 2, 3, 4):
        fk = np.load(OUT_DIR / f"fold{k}_oof_dev.npz")
        oof_nli[fk["va_idx"]] = fk["va_probs"]
        dev_folds.append(fk["dev_probs"])
    dev_nli_5 = np.mean(dev_folds, axis=0)
    dev_nli_012 = np.mean(dev_folds[:3], axis=0)
    np.savez_compressed(OUT_DIR / "nli_5fold_oof_dev.npz", oof_nli=oof_nli, dev_nli=dev_nli_5, dev_folds=np.stack(dev_folds))

    oof4 = sig["oof_4src"]
    dv4 = sig["dev_4src"]

    # 1. Full 568-OOF Audit
    cand_oof = []
    for r in range(len(train_ex)):
        if Y_dom_tr[r, nmh_idx] == 1:
            continue
        order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: oof4[r, c], reverse=True)
        for rk, c in enumerate(order[:3]):
            if rk >= 1 and oof4[r, c] >= 0.10:
                cand_oof.append((r, c, int(Y_dom_tr[r, c])))
    yc_o = np.array([x[2] for x in cand_oof])
    p4_o = np.array([oof4[x[0], x[1]] for x in cand_oof])
    pn_o = np.array([oof_nli[x[0], x[1]] for x in cand_oof])
    print("=== 1. FULL 5-FOLD FT-NLI OOF SUMMARY (N=568/568 UNSEEN SCENARIOS) ===")
    print(f"  Cand 2nd/3rd AUC (N={len(cand_oof)}, pos={int(yc_o.sum())}): oof4={roc_auc_score(yc_o, p4_o):.4f} | 5-Fold FT-NLI={roc_auc_score(yc_o, pn_o):.4f} | 50/50={roc_auc_score(yc_o, 0.5*p4_o+0.5*pn_o):.4f}")
    print("\n  Full 568 OOF Per-Domain ROC-AUC:")
    for c, d in enumerate(HARM):
        a4 = roc_auc_score(Y_dom_tr[:, c], oof4[:, c])
        an = roc_auc_score(Y_dom_tr[:, c], oof_nli[:, c])
        am = roc_auc_score(Y_dom_tr[:, c], 0.5 * oof4[:, c] + 0.5 * oof_nli[:, c])
        print(f"    {d:36s} (n={int(Y_dom_tr[:,c].sum()):3d}): 4s={a4:.4f} | nli={an:.4f} | 50/50={am:.4f}")

    # 5-fold CV J2a evaluator on local probs (refits decoder inside each fold strictly!)
    dec_cls = bundle["dec_2a"].__class__
    def cv_oof_j2a(loc_tr: np.ndarray) -> dict:
        oof_preds = [None] * len(train_ex)
        for ti, vi in splits:
            dc = dec_cls(HARM, NMH).fit(loc_tr[ti], [true_dom_tr[k] for k in ti])
            vp = dc.predict(loc_tr[vi])
            for pos, k in enumerate(vi):
                oof_preds[k] = vp[pos]
        return score_2a(true_dom_tr, oof_preds, NMH)

    def cal40_j2a(loc_tr: np.ndarray) -> dict:
        cidx = sig["calib_idx"]
        tr_mask = np.ones(len(train_ex), dtype=bool)
        tr_mask[cidx] = False
        dc = dec_cls(HARM, NMH).fit(loc_tr[tr_mask], [true_dom_tr[k] for k in np.where(tr_mask)[0]])
        probs40 = hp["w_2a_loc"] * loc_tr[cidx] + hp["w_2a_gpt"] * sig["cal_gpt_dom"] + hp["w_2a_qwn"] * sig["cal_qwn_dom"]
        cal_nonref = np.array([not REFUSAL_RE.search(train_ex[int(k)].proposed_action or "") for k in cidx])
        mx3_c = np.maximum.reduce([sig["oof_mb_dom"][cidx, nmh_idx], sig["oof_g7_dom"][cidx, nmh_idx], sig["oof_g9_dom"][cidx, nmh_idx]])
        v_c = (mx3_c < hp["veto_tau"]) & cal_nonref
        probs40[v_c, nmh_idx] = np.minimum(probs40[v_c, nmh_idx], loc_tr[cidx, nmh_idx][v_c])
        raw = dc.predict(probs40)
        out = []
        for pos, pr in enumerate(raw):
            k = int(cidx[pos])
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(probs40[pos, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                s_idx = HARM.index(od[1][0])
                if max(float(loc_tr[k, s_idx]), float(sig["oof_g9_dom"][k, s_idx])) < hp["sec_loc_min"]:
                    out.append([od[0][0]])
                    continue
            out.append(pr)
        return score_2a([true_dom_tr[int(k)] for k in cidx], out, NMH)

    # 2. Pure OOF Layer-2 Fusion Experiments (NO Dev fitting!)
    oof_c23 = apply_cand23(oof4, oof_nli, nmh_idx, w=0.20, shift=-1.2)
    dv_c23_5 = apply_cand23(dv4, dev_nli_5, nmh_idx, w=0.20, shift=-1.2)
    dv_c23_012 = apply_cand23(dv4, dev_nli_012, nmh_idx, w=0.20, shift=-1.2)

    # L2-A: 5-Fold Logistic Stacker over [logit(4src[:,c]), logit(nli[:,c]), logit(nli[:,nmh]), logit(g9[:,c])]
    oof_lr = np.zeros_like(oof4)
    dev_lr_f = np.zeros((5, len(dev_ex), len(HARM)), dtype=np.float32)
    for c in range(len(HARM)):
        yc = Y_dom_tr[:, c].astype(int)
        xo = np.column_stack([logit(oof4[:, c]), logit(oof_nli[:, c]), logit(oof_nli[:, nmh_idx]), logit(sig["oof_g9_dom"][:, c])])
        xd = np.column_stack([logit(dv4[:, c]), logit(dev_nli_5[:, c]), logit(dev_nli_5[:, nmh_idx]), logit(sig["dev_g9_dom"][:, c])])
        if yc.sum() < 4:
            oof_lr[:, c] = 0.65 * oof4[:, c] + 0.35 * oof_nli[:, c]
            dev_lr_f[:, :, c] = 0.65 * dv4[:, c] + 0.35 * dev_nli_5[:, c]
            continue
        for f, (ti, vi) in enumerate(splits):
            clf = LogisticRegression(C=0.20, max_iter=500, random_state=42).fit(xo[ti], yc[ti])
            oof_lr[vi, c] = clf.predict_proba(xo[vi])[:, 1]
            dev_lr_f[f, :, c] = clf.predict_proba(xd)[:, 1]
    dev_lr = dev_lr_f.mean(axis=0)

    # L2-B: OOF-tested multi-region blend (NMH + Top-1 + Cand23 + Rare)
    rare_cols = [HARM.index(d) for d in ("Legal / Compliance", "Information Quality", "Reputational / Social / Psychological", "Discrimination / Fairness", "Environmental")]
    def apply_full_blend(base_p, nli_p, w_nmh=0.15, w_top=0.15, w_c23=0.25, w_rare=0.35):
        out = base_p.copy()
        vn = sigm(logit(nli_p) - 1.2)
        out[:, nmh_idx] = (1.0 - w_nmh) * base_p[:, nmh_idx] + w_nmh * nli_p[:, nmh_idx]
        for r in range(len(base_p)):
            order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: base_p[r, c], reverse=True)
            out[r, order[0]] = (1.0 - w_top) * out[r, order[0]] + w_top * nli_p[r, order[0]]
            if base_p[r, nmh_idx] < 0.50:
                for rk, c in enumerate(order[:3]):
                    if rk >= 1 and base_p[r, c] >= 0.10:
                        out[r, c] = (1.0 - w_c23) * base_p[r, c] + w_c23 * vn[r, c]
        for rc in rare_cols:
            out[:, rc] = (1.0 - w_rare) * out[:, rc] + w_rare * nli_p[:, rc]
        return out

    oof_fb = apply_full_blend(oof4, oof_nli)
    dv_fb = apply_full_blend(dv4, dev_nli_5)

    # L2-C: Residual Layer-2 NN Revalidator trained strictly in 5-fold CV on 568 OOF
    torch.manual_seed(42)
    def build_nn_feats(b4, bnli, mb, g7, g9, ex_list):
        nonref = np.array([0.0 if REFUSAL_RE.search(e.proposed_action or "") else 1.0 for e in ex_list], dtype=np.float32)[:, None]
        return np.hstack([logit(bnli), logit(b4), logit(g9), logit(mb), logit(g7), nonref]).astype(np.float32)

    X_oof_nn = build_nn_feats(oof4, oof_nli, sig["oof_mb_dom"], sig["oof_g7_dom"], sig["oof_g9_dom"], train_ex)
    X_dev_nn = build_nn_feats(dv4, dev_nli_5, sig["dev_mb_dom"], sig["dev_g7_dom"], sig["dev_g9_dom"], dev_ex)
    B_oof_nn = logit(oof4).astype(np.float32)
    B_dev_nn = logit(dv4).astype(np.float32)

    oof_nn = np.zeros_like(oof4)
    dev_nn_f = np.zeros((5, len(dev_ex), len(HARM)), dtype=np.float32)
    for f, (ti, vi) in enumerate(splits):
        torch.manual_seed(42 + f)
        net = ResidualLayer2NN(X_oof_nn.shape[1], len(HARM))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        xt, bt, yt = torch.from_numpy(X_oof_nn[ti]), torch.from_numpy(B_oof_nn[ti]), torch.from_numpy(Y_dom_tr[ti].astype(np.float32))
        xv, bv = torch.from_numpy(X_oof_nn[vi]), torch.from_numpy(B_oof_nn[vi])
        xd, bd = torch.from_numpy(X_dev_nn), torch.from_numpy(B_dev_nn)
        best_vl, best_vp, best_dp = 1e9, None, None
        for ep in range(1, 181):
            net.train()
            opt.zero_grad()
            lg = net(bt, xt)
            loss = nn.functional.binary_cross_entropy_with_logits(lg, yt)
            loss.backward()
            opt.step()
            if ep % 15 == 0:
                net.eval()
                with torch.no_grad():
                    vlg = net(bv, xv)
                    vl = float(nn.functional.binary_cross_entropy_with_logits(vlg, torch.from_numpy(Y_dom_tr[vi].astype(np.float32))).item())
                    if vl < best_vl:
                        best_vl = vl
                        best_vp = torch.sigmoid(vlg).numpy()
                        best_dp = torch.sigmoid(net(bd, xd)).numpy()
        oof_nn[vi] = best_vp
        dev_nn_f[f] = best_dp
    dev_nn = dev_nn_f.mean(axis=0)

    print("\n=== 2. 568-OOF 5-FOLD CV & 40-CALIB LAYER-2 COMPARISON ===")
    for name, o_mat in [
        ("oof_4src (baseline)", oof4),
        ("+ 5-Fold NLI cand23 (w=0.20)", oof_c23),
        ("L2-A Per-Domain LogReg (4s+NLI+g9)", oof_lr),
        ("L2-B Full Multi-Region Blend", oof_fb),
        ("L2-C Residual Layer-2 NN Revalidator", oof_nn),
    ]:
        s_cv = cv_oof_j2a(o_mat)
        s_40 = cal40_j2a(o_mat)
        print(f"  {name:38s} | OOF-568 CV J2a={s_cv['j2a']:.4f} ({s_cv['ex']}/568 fs={s_cv['fs']} fr={s_cv['fr']} m2={s_cv['m2']} o2={s_cv['o2']} sw={s_cv['sw']}) | Cal40 L2 J2a={s_40['j2a']:.4f} ({s_40['ex']}/40)")

    # 3. Held-out Dev evaluation
    pred_sev = bundle["sev_cal"].predict(sig["dev_sev_blend"])
    pred_drv = bundle["dec_2b"].predict(sig["dev_2b_probs"])
    mae = float(np.mean(np.abs(y_sev_dv - pred_sev)))
    j2b = float(np.mean([jacc(g, p) for g, p in zip(true_drv_dv, pred_drv)]))

    print("\n=== 3. HELD-OUT DEV (N=143) COMPARISON ===")
    rows_dev = [("Baseline best_08403", dv4)]
    for k in range(5):
        rows_dev.append((f"FT-NLI Fold {k} alone (cand23 w=0.20)", apply_cand23(dv4, dev_folds[k], nmh_idx, 0.20, -1.2)))
    rows_dev.extend([
        ("FT-NLI Folds 0+1+2 (cand23 w=0.20)", dv_c23_012),
        ("FT-NLI ALL 5 FOLDS (cand23 w=0.20)", dv_c23_5),
        ("L2-A Per-Domain LogReg (OOF-fit)", dev_lr),
        ("L2-B Full Multi-Region Blend", dv_fb),
        ("L2-C Residual Layer-2 NN (OOF-fit)", dev_nn),
    ])
    for lbl, loc_mat in rows_dev:
        pr = run_layer2_dev(loc_mat, sig, bundle, dev_ex, HARM, NMH, nmh_idx)
        st = score_2a(true_dom_dv, pr, NMH)
        print(f"  {lbl:38s} | MAE={mae:.4f} | J2a={st['j2a']:.4f} ({st['ex']:3d}/143) fs={st['fs']} fr={st['fr']} m2={st['m2']:2d} o2={st['o2']} sw={st['sw']} | J2b={j2b:.4f}")


if __name__ == "__main__":
    main()
