"""OOF-strict Layer-2 Task 2a experiments combining Old5 + Rich5 + Residual NN + isolated veto tests."""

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

EXP11_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP11_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP10_DIR = ROOT_DIR / "experiments" / "experiment_10"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP11_DIR / "output"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)


def _load_exp03_dp():
    sys.path.insert(0, str(EXP03_DIR))
    spec = importlib.util.spec_from_file_location("exp03_dp_u2a", EXP03_DIR / "data_prep.py")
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


def stats(true_sets, pred_sets, nmh: str) -> dict:
    n = len(true_sets)
    j = float(np.mean([jacc(g, p) for g, p in zip(true_sets, pred_sets)]))
    ex = sum(set(g) == set(p) for g, p in zip(true_sets, pred_sets))
    fs = sum((nmh in p) and (nmh not in g) for g, p in zip(true_sets, pred_sets))
    fr = sum((nmh not in p) and (nmh in g) for g, p in zip(true_sets, pred_sets))
    m2 = sum((nmh not in p) and set(p) < set(g) for g, p in zip(true_sets, pred_sets))
    o2 = sum((nmh not in g) and (nmh not in p) and set(g) < set(p) for g, p in zip(true_sets, pred_sets))
    sw = n - ex - fs - fr - m2 - o2
    return {"j2a": j, "ex": ex, "n": n, "fs": fs, "fr": fr, "m2": m2, "o2": o2, "sw": sw}


def apply_cand23(base: np.ndarray, nli: np.ndarray, nmh_idx: int, w: float = 0.20, shift: float = -1.2) -> np.ndarray:
    vn = sigm(logit(nli) + shift)
    out = base.copy()
    for r in range(len(base)):
        if base[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(base.shape[1]) if c != nmh_idx], key=lambda c: base[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and base[r, c] >= 0.10:
                    out[r, c] = (1.0 - w) * base[r, c] + w * vn[r, c]
    return out


class ResidualLayer2NN(nn.Module):
    def __init__(self, in_dim: int, n_cls: int = 11):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(32, n_cls),
        )
        self.alpha = nn.Parameter(torch.full((n_cls,), 0.85))
        self.delta_scale = nn.Parameter(torch.tensor(0.75))

    def forward(self, base_logits: torch.Tensor, nli_logits: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        delta = torch.tanh(self.net(feats)) * self.delta_scale
        return self.alpha * base_logits + (1.0 - self.alpha) * nli_logits + delta


def main() -> None:
    dp = _load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(OUT_DIR / "nli_5fold_oof_dev.npz")
    rich5 = np.load(OUT_DIR / "nli_5fold_rich_oof_dev.npz")
    e10 = np.load(EXP10_DIR / "output" / "exp10_probs.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)
    hp = bundle["hyperparams"]
    oof4, dv4 = sig["oof_4src"], sig["dev_4src"]

    oof_c23 = apply_cand23(oof4, old5["oof_nli"], nmh_idx, 0.20, -1.2)
    dv_c23 = apply_cand23(dv4, old5["dev_nli"], nmh_idx, 0.20, -1.2)

    # Residual Layer-2 NN using Old5 + Rich5 + 4src + MB + G7 + G9 + Exp10
    def make_feats(b4, o_nli, r_nli, mb, g7, g9, t10, ex_list):
        nonref = np.array([0.0 if REFUSAL_RE.search(e.proposed_action or "") else 1.0 for e in ex_list], dtype=np.float32)[:, None]
        max_h4 = np.max(np.delete(b4, nmh_idx, axis=1), axis=1, keepdims=True)
        max_hr = np.max(np.delete(r_nli, nmh_idx, axis=1), axis=1, keepdims=True)
        return np.hstack([
            logit(o_nli), logit(r_nli), logit(b4), logit(g9), logit(mb), logit(g7), logit(t10),
            nonref, max_h4, max_hr,
        ]).astype(np.float32)

    X_oof = make_feats(oof4, old5["oof_nli"], rich5["oof_nli"], sig["oof_mb_dom"], sig["oof_g7_dom"], sig["oof_g9_dom"], e10["oof_dom"], train_ex)
    X_dev = make_feats(dv4, old5["dev_nli"], rich5["dev_nli"], sig["dev_mb_dom"], sig["dev_g7_dom"], sig["dev_g9_dom"], e10["dev_dom"], dev_ex)
    B_oof, N_oof = logit(oof4).astype(np.float32), logit(0.5 * old5["oof_nli"] + 0.5 * rich5["oof_nli"]).astype(np.float32)
    B_dev, N_dev = logit(dv4).astype(np.float32), logit(0.5 * old5["dev_nli"] + 0.5 * rich5["dev_nli"]).astype(np.float32)

    oof_nn = np.zeros_like(oof4)
    dev_nn_f = np.zeros((5, len(dev_ex), len(HARM)), dtype=np.float32)
    for f, (ti, vi) in enumerate(splits):
        torch.manual_seed(142 + f)
        net = ResidualLayer2NN(X_oof.shape[1], len(HARM))
        opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=3e-2)
        xt, bt, nt, yt = torch.from_numpy(X_oof[ti]), torch.from_numpy(B_oof[ti]), torch.from_numpy(N_oof[ti]), torch.from_numpy(Y_dom_tr[ti].astype(np.float32))
        xv, bv, nv = torch.from_numpy(X_oof[vi]), torch.from_numpy(B_oof[vi]), torch.from_numpy(N_oof[vi])
        xd, bd, nd = torch.from_numpy(X_dev), torch.from_numpy(B_dev), torch.from_numpy(N_dev)
        best_vl, best_vp, best_dp = 1e9, None, None
        for ep in range(1, 181):
            net.train()
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(net(bt, nt, xt), yt)
            loss.backward()
            opt.step()
            if ep % 15 == 0:
                net.eval()
                with torch.no_grad():
                    vlg = net(bv, nv, xv)
                    vl = float(nn.functional.binary_cross_entropy_with_logits(vlg, torch.from_numpy(Y_dom_tr[vi].astype(np.float32))).item())
                    if vl < best_vl:
                        best_vl = vl
                        best_vp = torch.sigmoid(vlg).numpy()
                        best_dp = torch.sigmoid(net(bd, nd, xd)).numpy()
        oof_nn[vi] = best_vp
        dev_nn_f[f] = best_dp
    dev_nn = dev_nn_f.mean(axis=0)

    dec_cls = bundle["dec_2a"].__class__
    def eval_oof(loc_tr, ref_mh=None):
        preds = [None] * len(train_ex)
        for ti, vi in splits:
            dc = dec_cls(HARM, NMH).fit(loc_tr[ti], [true_tr[k] for k in ti])
            p_vi = loc_tr[vi].copy()
            if ref_mh is not None:
                for pos in range(len(vi)):
                    mh = float(np.max(np.delete(p_vi[pos], nmh_idx)))
                    if mh >= ref_mh:
                        p_vi[pos, nmh_idx] = min(p_vi[pos, nmh_idx], 1.0 - mh)
            vp = dc.predict(p_vi)
            for pos, k in enumerate(vi):
                preds[k] = vp[pos]
        return stats(true_tr, preds, NMH)

    def eval_cal40(loc_tr, veto_mode="orig", veto_tau=0.18, ref_mh=None):
        cidx = sig["calib_idx"]
        tr_mask = np.ones(len(train_ex), dtype=bool)
        tr_mask[cidx] = False
        dc = dec_cls(HARM, NMH).fit(loc_tr[tr_mask], [true_tr[k] for k in np.where(tr_mask)[0]])
        probs = hp["w_2a_loc"] * loc_tr[cidx] + hp["w_2a_gpt"] * sig["cal_gpt_dom"] + hp["w_2a_qwn"] * sig["cal_qwn_dom"]
        cal_nonref = np.array([not REFUSAL_RE.search(train_ex[int(k)].proposed_action or "") for k in cidx])
        if veto_mode == "orig":
            mx = np.maximum.reduce([sig["oof_mb_dom"][cidx, nmh_idx], sig["oof_g7_dom"][cidx, nmh_idx], sig["oof_g9_dom"][cidx, nmh_idx]])
        else:
            mx = np.median(np.column_stack([sig["oof_mb_dom"][cidx, nmh_idx], sig["oof_g7_dom"][cidx, nmh_idx], sig["oof_g9_dom"][cidx, nmh_idx], rich5["oof_nli"][cidx, nmh_idx]]), axis=1)
        v = (mx < veto_tau) & cal_nonref
        probs[v, nmh_idx] = np.minimum(probs[v, nmh_idx], loc_tr[cidx, nmh_idx][v])
        if ref_mh is not None:
            for pos, k in enumerate(cidx):
                mh = float(np.max(np.delete(loc_tr[k], nmh_idx)))
                if mh >= ref_mh:
                    probs[pos, nmh_idx] = min(probs[pos, nmh_idx], 1.0 - mh)
        raw = dc.predict(probs)
        out = []
        for pos, pr in enumerate(raw):
            k = int(cidx[pos])
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(probs[pos, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_tr[k, si]), float(sig["oof_g9_dom"][k, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]]); continue
            out.append(pr)
        return stats([true_tr[int(k)] for k in cidx], out, NMH)

    def eval_dev(loc_dv, veto_mode="orig", veto_tau=0.18, ref_mh=None):
        dom_probs = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        if veto_mode == "orig":
            mx = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        else:
            mx = np.median(np.column_stack([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx], rich5["dev_nli"][:, nmh_idx]]), axis=1)
        v = (mx < veto_tau) & dv_nonref
        dom_probs[v, nmh_idx] = np.minimum(dom_probs[v, nmh_idx], loc_dv[v, nmh_idx])
        if ref_mh is not None:
            for r in range(len(dev_ex)):
                mh = float(np.max(np.delete(loc_dv[r], nmh_idx)))
                if mh >= ref_mh:
                    dom_probs[r, nmh_idx] = min(dom_probs[r, nmh_idx], 1.0 - mh)
        raw = bundle["dec_2a"].predict(dom_probs)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dom_probs[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_dv[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]]); continue
            out.append(pr)
        return stats(true_dv, out, NMH)

    # Strong-NLI rescue for rare/swapped/high-conf candidates (>0.75) when 4src < 0.10 or Top-1 swap
    def strong_nli_boost(loc_base, r_nli, boost_w=0.25):
        out = loc_base.copy()
        for r in range(len(out)):
            if out[r, nmh_idx] < 0.50:
                for c in range(len(HARM)):
                    if c != nmh_idx and r_nli[r, c] >= 0.72 and out[r, c] < 0.35:
                        out[r, c] = (1.0 - boost_w) * out[r, c] + boost_w * r_nli[r, c]
        return out

    oof_mix = 0.65 * oof_c23 + 0.35 * oof_nn
    dv_mix = 0.65 * dv_c23 + 0.35 * dev_nn
    oof_boost = strong_nli_boost(oof_c23, rich5["oof_nli"], 0.25)
    dv_boost = strong_nli_boost(dv_c23, rich5["dev_nli"], 0.25)

    print("=== 568-OOF CV / CAL-40 / DEV EVALUATION ===")
    configs = [
        ("Old5 cand23 base", oof_c23, dv_c23, "orig", 0.18, None),
        ("Old5 cand23 + ref_mh>=0.65 ONLY", oof_c23, dv_c23, "orig", 0.18, 0.65),
        ("Old5 cand23 + ref_mh>=0.70 ONLY", oof_c23, dv_c23, "orig", 0.18, 0.70),
        ("Old5 cand23 + median veto<0.25", oof_c23, dv_c23, "med", 0.25, None),
        ("Rich5+NLI>=0.72 boost (0.25)", oof_boost, dv_boost, "orig", 0.18, None),
        ("L2-NN (Old+Rich+Exp10)", oof_nn, dev_nn, "orig", 0.18, None),
        ("65% cand23 + 35% L2-NN", oof_mix, dv_mix, "orig", 0.18, None),
        ("65% cand23 + 35% L2-NN + mh>=0.70", oof_mix, dv_mix, "orig", 0.18, 0.70),
    ]
    for name, o_m, d_m, vm, vt, rmh in configs:
        s_o = eval_oof(o_m, ref_mh=rmh)
        s_4 = eval_cal40(o_m, veto_mode=vm, veto_tau=vt, ref_mh=rmh)
        s_d = eval_dev(d_m, veto_mode=vm, veto_tau=vt, ref_mh=rmh)
        print(
            f"  {name:36s} | OOF568={s_o['j2a']:.4f} (fs={s_o['fs']:2d},fr={s_o['fr']:2d}) | "
            f"Cal40={s_4['j2a']:.4f} (fs={s_4['fs']},fr={s_4['fr']}) | "
            f"DEV={s_d['j2a']:.4f} ({s_d['ex']:3d}/143 fs={s_d['fs']} fr={s_d['fr']} m2={s_d['m2']:2d} o2={s_d['o2']} sw={s_d['sw']})"
        )


if __name__ == "__main__":
    main()
