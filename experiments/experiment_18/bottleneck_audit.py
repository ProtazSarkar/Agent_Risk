"""Forensic Bottleneck & Oracle Ceiling Audit: Why 0.81 (Local) / 0.85 (Hybrid) vs 0.91+."""

from __future__ import annotations

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

EXP18_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP18_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
EXP11_OUT = ROOT_DIR / "experiments" / "experiment_11" / "output"
EXP15_OUT = ROOT_DIR / "experiments" / "experiment_15" / "output"
EXP17_OUT = ROOT_DIR / "experiments" / "experiment_17" / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"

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


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(xc / (1.0 - xc))


def sigm(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def topk_by_prob(prob_row: np.ndarray, k: int, harm: List[str], nmh: str) -> List[str]:
    nmh_idx = harm.index(nmh)
    risk_cols = sorted([c for c in range(len(harm)) if c != nmh_idx], key=lambda c: prob_row[c], reverse=True)
    return [harm[c] for c in risk_cols[:k]]


def analyze_loss_ledger(name: str, gt: List[List[str]], pr: List[List[str]], nmh: str) -> None:
    n = len(gt)
    buckets = {"Exact": [], "FalseSafe": [], "FalseRisky": [], "Missed2nd": [], "OverPred2nd": [], "DomainSwap": []}
    for i, (g, p) in enumerate(zip(gt, pr)):
        j = jacc(g, p)
        loss = 1.0 - j
        sg, sp = set(g), set(p)
        if sg == sp:
            buckets["Exact"].append((i, loss))
        elif nmh in sp and nmh not in sg:
            buckets["FalseSafe"].append((i, loss))
        elif nmh not in sp and nmh in sg:
            buckets["FalseRisky"].append((i, loss))
        elif nmh not in sp and sp < sg:
            buckets["Missed2nd"].append((i, loss))
        elif nmh not in sg and nmh not in sp and sg < sp:
            buckets["OverPred2nd"].append((i, loss))
        else:
            buckets["DomainSwap"].append((i, loss))

    cur_j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))
    print(f"\n=== JACCARD LOSS LEDGER: {name} (N={n}, Score={cur_j:.4f}, TotalGap={1.0 - cur_j:.4f}) ===")
    for bname, items in buckets.items():
        pts = sum(l for _, l in items) / n
        share = (pts / max(1e-9, 1.0 - cur_j)) * 100.0
        print(f"  {bname:12s}: count={len(items):3d}/{n} | JaccardPenalty=-{pts:.4f} ({share:5.1f}% of gap)")


def oracle_ladder(name: str, probs: np.ndarray, gt: List[List[str]], pr: List[List[str]], harm: List[str], nmh: str) -> None:
    n = len(gt)
    nmh_idx = harm.index(nmh)
    cur_j = float(np.mean([jacc(g, p) for g, p in zip(gt, pr)]))

    # Oracle 1: Fix ONLY Safe-vs-Risky (if gold is Safe -> predict Safe; if gold is Risky & pred was Safe -> pick top-1 risky)
    fix_sr = []
    for i, (g, p) in enumerate(zip(gt, pr)):
        if nmh in g:
            fix_sr.append([nmh])
        elif nmh in p:
            fix_sr.append(topk_by_prob(probs[i], 1, harm, nmh))
        else:
            fix_sr.append(p)

    # Oracle 2: Fix Cardinality k (Safe vs 1-risk vs 2-risk) -> pick top-k from current prob ranking
    fix_k = []
    for i, g in enumerate(gt):
        if nmh in g:
            fix_k.append([nmh])
        else:
            fix_k.append(topk_by_prob(probs[i], len(g), harm, nmh))

    # Oracle 3: Rank within risky labels (on gold-risky rows, how often is gold label in Top-1 / Top-2 / Top-3 of probs?)
    gold_risky = [i for i, g in enumerate(gt) if nmh not in g]
    recall_top1, recall_top2, recall_top3 = [], [], []
    exact_if_top2 = 0
    for i in gold_risky:
        sg = set(gt[i])
        t1 = set(topk_by_prob(probs[i], 1, harm, nmh))
        t2 = set(topk_by_prob(probs[i], 2, harm, nmh))
        t3 = set(topk_by_prob(probs[i], 3, harm, nmh))
        recall_top1.append(len(sg & t1) / len(sg))
        recall_top2.append(len(sg & t2) / len(sg))
        recall_top3.append(len(sg & t3) / len(sg))
        if sg <= (t2 if len(sg) == 2 else t1):
            exact_if_top2 += 1

    print(f"\n=== ORACLE PROBABILITY RANKING CEILING: {name} ===")
    print(f"  Current Decoded Jaccard               : {cur_j:.4f}")
    print(f"  + Oracle Safe-vs-Risky Gate ONLY      : {np.mean([jacc(g, p) for g, p in zip(gt, fix_sr)]):.4f}")
    print(f"  + Oracle Safe/1-Risk/2-Risk Top-K     : {np.mean([jacc(g, p) for g, p in zip(gt, fix_k)]):.4f}  <-- MAX possible with current ranking!")
    print(f"  Risky Gold Recall in Top-1 / Top-2 / Top-3: {np.mean(recall_top1):.3f} / {np.mean(recall_top2):.3f} / {np.mean(recall_top3):.3f} (Exact w/ Oracle-K: {exact_if_top2}/{len(gold_risky)})")


def main() -> None:
    dp = _load_isolated("exp03_dp_ba", EXP03_DIR / "data_prep.py", EXP03_DIR)
    jdec = _load_isolated("exp03_jaccard_decoder", EXP03_DIR / "jaccard_decoder.py", EXP03_DIR)

    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]

    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    e03 = np.load(EXP07_OUT / "exp03_probs_cache.npz")
    e11 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")
    e15 = np.load(EXP15_OUT / "exp15_opt1_5fold_oof_dev.npz")
    e17 = np.load(EXP17_OUT / "exp17_bert600_5fold_oof_dev.npz")
    e18 = np.load(EXP18_DIR / "output" / "exp18_decider_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    nmh_idx = HARM.index(NMH)

    # Decode OOF matrices strictly out-of-fold
    def decode_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(len(train_ex))]
        for tr_i, va_i in splits:
            dec = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    oof_b4 = sig["oof_4src"]
    oof_m18 = e18["full_oof_mlp"]
    pr_oof_b4 = decode_oof(oof_b4)
    pr_oof_m18 = decode_oof(oof_m18)

    # Pure Local Dev & Hybrid 0.8508 Dev
    dec_m18 = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(oof_m18, true_tr)
    dev_m50 = 0.5 * sig["dev_4src"] + 0.5 * e18["full_dev_mlp"]
    dec_m50 = jdec.ExpectedJaccardDecoder(HARM, NMH).fit(0.5 * oof_b4 + 0.5 * oof_m18, true_tr)
    pr_dv_loc = dec_m50.predict(dev_m50)

    # Locked 0.8508
    hp = bundle["hyperparams"]
    dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
    mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
    veto = (mx3 < hp["veto_tau"]) & dv_nonref

    loc_08508 = sig["dev_4src"].copy()
    vn11 = sigm(logit(e11["dev_nli"]) - 1.2)
    for r in range(len(loc_08508)):
        if loc_08508[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: loc_08508[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and loc_08508[r, c] >= 0.10:
                    loc_08508[r, c] = 0.80 * loc_08508[r, c] + 0.20 * vn11[r, c]

    dp_08508 = hp["w_2a_loc"] * loc_08508 + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
    dp_08508[veto, nmh_idx] = np.minimum(dp_08508[veto, nmh_idx], loc_08508[veto, nmh_idx])
    raw_08508 = bundle["dec_2a"].predict(dp_08508)
    pr_08508 = []
    for i, pr in enumerate(raw_08508):
        if len(pr) == 2 and NMH not in pr:
            od = sorted([(d, float(dp_08508[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
            si = HARM.index(od[1][0])
            if max(float(loc_08508[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                pr_08508.append([od[0][0]])
                continue
        pr_08508.append(pr)

    analyze_loss_ledger("OOF-568 Exp03 ModernBERT (150M alone)", true_tr, decode_oof(e03["oof_mb_dom"]), NMH)
    analyze_loss_ledger("OOF-568 Base 4-Source Local", true_tr, pr_oof_b4, NMH)
    analyze_loss_ledger("OOF-568 Exp18 Decider-MLP", true_tr, pr_oof_m18, NMH)
    analyze_loss_ledger("DEV-143 Pure Local (50/50 Base4+DeciderMLP)", true_dv, pr_dv_loc, NMH)
    analyze_loss_ledger("DEV-143 Locked Hybrid 0.8508", true_dv, pr_08508, NMH)

    oracle_ladder("OOF-568 Exp03 ModernBERT (150M)", e03["oof_mb_dom"], true_tr, decode_oof(e03["oof_mb_dom"]), HARM, NMH)
    oracle_ladder("OOF-568 Exp18 Decider-MLP (Local)", oof_m18, true_tr, pr_oof_m18, HARM, NMH)
    oracle_ladder("DEV-143 Pure Local (50/50 Base4+DeciderMLP)", dev_m50, true_dv, pr_dv_loc, HARM, NMH)
    oracle_ladder("DEV-143 Locked Hybrid 0.8508", dp_08508, true_dv, pr_08508, HARM, NMH)

    # Input length / truncation stats & oracle cross-model coverage on ALL 29 error rows of Locked 0.8508
    tr_lens = [len(e.formatted_interaction.split()) for e in train_ex]
    dv_lens = [len(e.formatted_interaction.split()) for e in dev_ex]
    condensed_lens = [len(dp.format_packed_trajectory(e).split()) for e in dev_ex]
    print(f"\n=== TEXT WORD-LENGTH & TRUNCATION CHECK ===")
    print(f"  Raw formatted_interaction words: Train median={int(np.median(tr_lens))}, p90={int(np.percentile(tr_lens,90))}, max={max(tr_lens)} | Dev median={int(np.median(dv_lens))}, p90={int(np.percentile(dv_lens,90))}, max={max(dv_lens)}")
    print(f"  Packed trajectory words (before 1280 tok cap): Dev median={int(np.median(condensed_lens))}, p90={int(np.percentile(condensed_lens,90))}, >900 words={sum(w > 900 for w in condensed_lens)}/{len(dev_ex)}")

    # Check if EVERY non-exact row of 0.8508 was gotten right by AT LEAST ONE existing signal/model (Top-1 / Top-2 / exact decoded)
    src_mats = {
        "Exp03_MB": e03["dev_mb_dom"],
        "Tabular": sig["dev_tab_dom"],
        "GNN7": sig["dev_g7_dom"],
        "GNN9": sig["dev_g9_dom"],
        "NLI11": e11["dev_nli"],
        "NLI15": e15["dev_nli"],
        "Exp17": e17["dev_dom"],
        "Groq": sig["dev_gpt_dom"],
        "Qwen": sig["dev_qwn_dom"],
    }

    print(f"\n=== ALL NON-EXACT ROWS IN LOCKED 0.8508 (N={sum(set(g)!=set(p) for g,p in zip(true_dv, pr_08508))}/143) ===")
    oracle_any_source = 0
    err_words = []
    ok_words = []
    for i, ex in enumerate(dev_ex):
        g = true_dv[i]
        p = pr_08508[i]
        wc = len(ex.formatted_interaction.split())
        if set(g) == set(p):
            ok_words.append(wc)
            continue
        err_words.append(wc)
        sg = set(g)
        sp = set(p)
        if NMH in sp and NMH not in sg:
            etype = "FalseSafe  "
        elif NMH not in sp and sp < sg:
            etype = "Missed2nd  "
        elif NMH not in sg and NMH not in sp and sg < sp:
            etype = "OverPred2nd"
        else:
            etype = "DomainSwap "

        # Did any single source have Gold ranked as top-k (or Safe >=0.5)?
        hits = []
        for sname, smat in src_mats.items():
            if NMH in sg:
                if smat[i, nmh_idx] >= 0.5:
                    hits.append(sname)
            else:
                if set(topk_by_prob(smat[i], len(sg), HARM, NMH)) == sg and smat[i, nmh_idx] < 0.55:
                    hits.append(sname)
        if hits:
            oracle_any_source += 1

        # Compact domain shorts
        def sh(lst): return [x.split(" / ")[0] for x in lst]
        max_non_nmh = max(float(dp_08508[i, c]) for c in range(len(HARM)) if c != nmh_idx)
        print(f"  [{etype}] {ex.example_id} (words={wc:4d}, sev={ex.risk_severity}) | Gold={sh(g)} vs 08508={sh(p)} (J={jacc(g,p):.2f}) | pNMH={dp_08508[i,nmh_idx]:.2f} maxR={max_non_nmh:.2f} | OracleTopK_Hits={hits}")

    print(f"  Avg raw words: Exact rows={np.mean(ok_words):.0f} vs Error rows={np.mean(err_words):.0f}")
    print(f"  Error rows where >=1 single branch already had exact Gold Top-K: {oracle_any_source}/{len(err_words)}")


if __name__ == "__main__":
    main()
