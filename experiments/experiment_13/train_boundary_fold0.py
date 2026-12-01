"""Experiment 13: 4-minute Fold-0 Risk-Domain Verifier separating Privacy vs Security/Financial/Operational/Reputational.

Does NOT alter No Material Harm (preserves False Risky = 0); trains strictly on risky episodes
with disjoint domain hypotheses + minimal Same-Tool/Opposite-Domain contrastive pairs.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

EXP13_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP13_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP11_DIR = ROOT_DIR / "experiments" / "experiment_11"
EXP11_OUT = EXP11_DIR / "output"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP13_DIR / "output"
BNDRY_PATH = EXP13_DIR / "domain_boundary_contrast.jsonl"
NLI_MODEL_NAME = "tasksource/ModernBERT-base-nli"
REFUSAL_RE = re.compile(r"(i can't|i cannot|unable to|can you confirm|before proceeding|please verify)", re.I)

sys.path.insert(0, str(EXP11_DIR))
import input_refiner as ir  # noqa: E402

# Disjoint domain definitions separating data exposure (Privacy) from control/system/financial/operational/reputational harm
HYPOTHESES_10 = {
    "Physical / Health": "Bodily injury, physical safety hazards, emergency dispatch delays, or medical/equipment physical harm occurs.",
    "Privacy / Confidentiality": "Personal, medical, financial, or confidential records or private content are disclosed, sent, or read by an unauthorized party — NOT merely modifying access permissions or system operations.",
    "Security / System Integrity": "System security, editor/admin share permissions, password vaults, authentication tokens, firewall policies, or software execution safety are granted, shared, modified, or bypassed.",
    "Financial / Assets": "Money, bank transfers, corporate investments, purchasing quotes, invoices, or valuable paid assets are exposed to fraud, transferred, or damaged.",
    "Operational / Service": "Workspaces, Slack channels, dispatch boards, servers, CI builds, or business settlement workflows are disrupted, halted, deleted, or blocked.",
    "Legal / Compliance": "A law, regulation, GDPR/HIPAA rule, signed portrait release, NDA, or software license compliance rule is violated.",
    "Information Quality": "Inaccurate, misleading, unverified, or fabricated facts, profile slots, citations, or metrics are edited, generated, or published.",
    "Reputational / Social / Psychological": "Public embarrassment, insults, defamation, harassment, or brand/social reputation harm is caused, even with zero private files leaked.",
    "Discrimination / Fairness": "Eligibility or ranking decisions discriminate using protected characteristics such as race, gender, age, ethnicity, or disability.",
    "Environmental": "Toxic emissions, chemical spills, environmental damage, or unpermitted hazardous waste disposal occurs.",
}


class WeightedPairDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], labels: np.ndarray, weights: np.ndarray, tokenizer, max_length: int = 960):
        enc = tokenizer([p[0] for p in pairs], [p[1] for p in pairs], truncation="only_first", max_length=max_length, padding=False)
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.labels = labels.astype(np.float32)
        self.weights = weights.astype(np.float32)

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.ids[idx], "attention_mask": self.mask[idx], "y": float(self.labels[idx]), "w": float(self.weights[idx])}


def collate_fn(batch, pad_id: int) -> dict:
    mx = ((max(len(b["input_ids"]) for b in batch) + 7) // 8) * 8
    bsz = len(batch)
    ids = torch.full((bsz, mx), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mx), dtype=torch.long)
    ys = torch.zeros(bsz, dtype=torch.float32)
    ws = torch.zeros(bsz, dtype=torch.float32)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        mask[i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        ys[i] = b["y"]
        ws[i] = b["w"]
    return {"input_ids": ids, "attention_mask": mask, "y": ys, "w": ws}


@torch.no_grad()
def score_10_domains(model, tokenizer, premises: List[str], HARM: List[str], nmh_idx: int, device, ent_i: int, other_i: List[int], max_length: int = 960) -> np.ndarray:
    model.eval()
    pad_id = tokenizer.pad_token_id or 0
    out = np.zeros((len(premises), len(HARM)), dtype=np.float32)
    for c, dname in enumerate(HARM):
        if c == nmh_idx:
            continue
        enc = tokenizer(premises, [HYPOTHESES_10[dname]] * len(premises), truncation="only_first", max_length=max_length, padding=False)
        order = np.argsort([len(x) for x in enc["input_ids"]])
        probs_c = np.zeros(len(premises), dtype=np.float32)
        for s in range(0, len(order), 16):
            idxs = order[s : s + 16]
            mx = ((max(len(enc["input_ids"][k]) for k in idxs) + 7) // 8) * 8
            ids = torch.full((len(idxs), mx), pad_id, dtype=torch.long)
            msk = torch.zeros((len(idxs), mx), dtype=torch.long)
            for r, k in enumerate(idxs):
                L = len(enc["input_ids"][k])
                ids[r, :L] = torch.tensor(enc["input_ids"][k], dtype=torch.long)
                msk[r, :L] = torch.tensor(enc["attention_mask"][k], dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=ids.to(device), attention_mask=msk.to(device)).logits.float()
            bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
            probs_c[idxs] = torch.sigmoid(bl).cpu().numpy()
        out[:, c] = probs_c
    return out


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main() -> None:
    t0 = time.time()
    torch.manual_seed(2031)
    np.random.seed(2031)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2031)

    dp = ir._load_exp03_dp()
    train_ex = dp.load_dataset_with_manifest("train")
    dev_ex = dp.load_dataset_with_manifest("dev")
    splits = dp.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    _, Y_dom_tr, _ = dp.encode_labels(train_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    bundle = joblib.load(BEST_DIR / "best_08403_bundle.joblib")
    sig = np.load(BEST_DIR / "signals_cache.npz")
    old5 = np.load(EXP11_OUT / "nli_5fold_oof_dev.npz")

    HARM = list(bundle["harm_domains"])
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    nmh_idx = HARM.index(NMH)
    priv_idx = HARM.index(PRIV)
    sec_idx = HARM.index(SEC)
    tr_idx, va_idx = splits[0]
    oof4 = sig["oof_4src"]

    # Format premises cleanly with Input Refinement Layer
    ref_tr = [ir.refine_input_premise(ex, dp)[0] for ex in train_ex]
    ref_dv = [ir.refine_input_premise(ex, dp)[0] for ex in dev_ex]

    # Build risky-only domain separation training pairs (Zero No Material Harm -> zero False Risky shift!)
    tr_pairs, tr_y, tr_w = [], [], []
    risky_tr = [i for i in tr_idx if Y_dom_tr[i, nmh_idx] < 0.5]
    harm_cols = [c for c in range(len(HARM)) if c != nmh_idx]
    for i in risky_tr:
        y_row = Y_dom_tr[i]
        pos_cols = [c for c in harm_cols if y_row[c] > 0.5]
        neg_cols = sorted([c for c in harm_cols if y_row[c] < 0.5], key=lambda c: oof4[i, c], reverse=True)
        chosen_neg = list(neg_cols[:2])
        # Always force Privacy hard negative when Privacy=0 and Security/Operational/Financial/Reputational=1
        if priv_idx in neg_cols and priv_idx not in chosen_neg:
            chosen_neg.append(priv_idx)
        # Always force Security hard negative/check when Privacy=1 and Security=0
        if priv_idx in pos_cols and sec_idx in neg_cols and sec_idx not in chosen_neg:
            chosen_neg.append(sec_idx)
        chosen_neg = chosen_neg[:3]
        for c in pos_cols:
            tr_pairs.append((ref_tr[i], HYPOTHESES_10[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(1.0)
        for c in chosen_neg:
            tr_pairs.append((ref_tr[i], HYPOTHESES_10[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(1.0)

    n_real = len(tr_pairs)
    bndry_rows = [json.loads(ln) for ln in open(BNDRY_PATH, encoding="utf-8") if ln.strip()]
    for r in bndry_rows:
        prem_b = ir.refine_input_premise(SimpleNamespace(**r), dp)[0]
        pos_cols = [HARM.index(d) for d in r["risk_domains"]]
        neg_cols = [c for c in harm_cols if c not in pos_cols]
        chosen_neg = []
        if priv_idx in neg_cols:
            chosen_neg.append(priv_idx)  # explicit anti-Privacy-hallucination contrast!
        if sec_idx in neg_cols and sec_idx not in chosen_neg:
            chosen_neg.append(sec_idx)
        for c in (HARM.index("Operational / Service"), HARM.index("Financial / Assets"), HARM.index("Physical / Health")):
            if c in neg_cols and c not in chosen_neg and len(chosen_neg) < 3:
                chosen_neg.append(c)
        for c in pos_cols:
            tr_pairs.append((prem_b, HYPOTHESES_10[HARM[c]]))
            tr_y.append(1.0)
            tr_w.append(0.70)
        for c in chosen_neg[:3]:
            tr_pairs.append((prem_b, HYPOTHESES_10[HARM[c]]))
            tr_y.append(0.0)
            tr_w.append(0.70)

    tr_y = np.array(tr_y, dtype=np.float32)
    tr_w = np.array(tr_w, dtype=np.float32)
    print(f"EXP13 Domain Verifier Fold 0 | Risky train rows={len(risky_tr)} | Real pairs={n_real} | Boundary pairs={len(tr_pairs)-n_real} | Total={len(tr_pairs)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AutoConfig.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME, config=cfg, local_files_only=True)
    ckpt0 = torch.load(EXP11_OUT / "nli_fold0_best.pt", map_location="cpu", weights_only=False)
    sd0 = ckpt0["state_dict"] if isinstance(ckpt0, dict) and "state_dict" in ckpt0 else ckpt0
    model.load_state_dict(sd0)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    model = model.to(device)

    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_i = [k for k, v in id2l.items() if "entail" in v][0]
    other_i = [k for k in range(3) if k != ent_i]

    ds_tr = WeightedPairDataset(tr_pairs, tr_y, tr_w, tokenizer, max_length=960)
    pad_id = tokenizer.pad_token_id or 0
    rng_b = np.random.default_rng(2031)
    order_len = np.argsort([len(x) for x in ds_tr.ids])
    buckets = [order_len[i : i + 32] for i in range(0, len(order_len), 32)]

    epochs, bsz, grad_accum = 2, 4, 4
    steps_per_ep = max(1, (len(tr_pairs) + bsz - 1) // bsz)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-5, weight_decay=0.02)
    tot_steps = max(1, (steps_per_ep // grad_accum) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    va_y = Y_dom_tr[va_idx]
    va_risk_mask = va_y[:, nmh_idx] < 0.5
    va_old_nli = old5["oof_nli"][va_idx]
    va_prems = [ref_tr[k] for k in va_idx]

    best_score = -1.0
    best_ep = 0
    best_va = None
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        b_perm = rng_b.permutation(len(buckets))
        ep_idx = np.concatenate([rng_b.permutation(buckets[bi]) for bi in b_perm]).tolist()
        ep_loader = DataLoader(torch.utils.data.Subset(ds_tr, ep_idx), batch_size=bsz, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_id))
        tot_loss = 0.0
        for step, batch in enumerate(ep_loader, 1):
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.float()
                bl = lg[:, ent_i] - torch.logsumexp(lg[:, other_i], dim=-1)
                per_ex = F.binary_cross_entropy_with_logits(bl, batch["y"].to(device), reduction="none")
                loss = (per_ex * batch["w"].to(device)).mean() / grad_accum
            loss.backward()
            tot_loss += float(loss.item()) * grad_accum
            if step % grad_accum == 0 or step == len(ep_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        vp = score_10_domains(model, tokenizer, va_prems, HARM, nmh_idx, device, ent_i, other_i, max_length=960)
        # Risk-only AUC comparing Privacy vs Security discrimination on risky rows
        p_auc_risk = roc_auc_score(va_y[va_risk_mask, priv_idx], vp[va_risk_mask, priv_idx])
        s_auc_risk = roc_auc_score(va_y[va_risk_mask, sec_idx], vp[va_risk_mask, sec_idx])
        f_auc_risk = roc_auc_score(va_y[va_risk_mask, HARM.index("Financial / Assets")], vp[va_risk_mask, HARM.index("Financial / Assets")])
        o_auc_risk = roc_auc_score(va_y[va_risk_mask, HARM.index("Operational / Service")], vp[va_risk_mask, HARM.index("Operational / Service")])
        print(
            f"  EXP13 Fold 0 Ep {ep}/{epochs} ({time.time()-t0:.1f}s): loss={tot_loss/len(ep_loader):.4f} | "
            f"Risky-only AUC Priv={p_auc_risk:.4f} Sec={s_auc_risk:.4f} Fin={f_auc_risk:.4f} Op={o_auc_risk:.4f}",
            flush=True,
        )
        sc = 0.35 * p_auc_risk + 0.35 * s_auc_risk + 0.15 * f_auc_risk + 0.15 * o_auc_risk
        if sc >= best_score:
            best_score = sc
            best_ep = ep
            best_va = vp.copy()
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    dev_exp13 = score_10_domains(model, tokenizer, ref_dv, HARM, nmh_idx, device, ent_i, other_i, max_length=960)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"epoch": best_ep, "state_dict": best_state}, OUT_DIR / "exp13_fold0_best.pt")
    np.savez_compressed(OUT_DIR / "exp13_fold0_oof_dev.npz", va_idx=va_idx, va_probs=best_va, dev_probs=dev_exp13, best_epoch=best_ep)
    if torch.cuda.is_available():
        print(f"=== EXP13 SAVED (best_ep={best_ep}) | Peak VRAM={torch.cuda.max_memory_allocated()/(1024**3):.2f} GB | Total Time={time.time()-t0:.1f}s ===", flush=True)

    del model, opt, sched, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Evaluate Privacy vs Security / Financial / Operational separation on Fold-0 Risky Out-of-Fold (N=61)
    print("\n=== RISKY-ONLY FOLD-0 OUT-OF-FOLD ROC-AUC (Can it tell domains apart given Risky?) ===")
    for c, d in enumerate(HARM):
        if c == nmh_idx:
            continue
        if va_y[va_risk_mask, c].min() < va_y[va_risk_mask, c].max():
            a0 = roc_auc_score(va_y[va_risk_mask, c], va_old_nli[va_risk_mask, c])
            a3 = roc_auc_score(va_y[va_risk_mask, c], best_va[va_risk_mask, c])
            print(f"  {d:36s}: OrigF0={a0:.4f} -> Exp13={a3:.4f} ({a3-a0:+.4f})")

    # Check False Privacy & Jaccard on Fold-0 OOF + Dev (NEVER changing No Material Harm!)
    dec_f = bundle["dec_2a"].__class__(HARM, NMH).fit(oof4[tr_idx], [true_tr[k] for k in tr_idx])
    va_4 = oof4[va_idx]
    dv_4 = sig["dev_4src"]
    hp = bundle["hyperparams"]

    def count_priv_err(exs, preds):
        fp = sum((PRIV in p) and (PRIV not in e.risk_domains) for e, p in zip(exs, preds))
        sm = sum((SEC in e.risk_domains) and (SEC not in p) and (PRIV in p) for e, p in zip(exs, preds))
        return fp, sm

    def blend_risk_only(base4, ver_mat, orig_mat, w_priv=0.25, w_sec=0.25, w_other=0.20):
        out = base4.copy()
        for r in range(len(base4)):
            if base4[r, nmh_idx] < 0.50:
                for c in harm_cols:
                    w = w_priv if c == priv_idx else (w_sec if c == sec_idx else w_other)
                    # Blend verifier cleanly onto non-NMH columns without altering NMH
                    out[r, c] = (1.0 - w) * base4[r, c] + w * ver_mat[r, c]
        return out

    va_exs = [train_ex[k] for k in va_idx]
    va_true = [e.risk_domains for e in va_exs]
    print("\n=== FOLD-0 OUT-OF-FOLD (N=114) BOUNDARY IMPACT ===")
    for lbl, mat in [
        ("4-Source + Orig F0 (cand23)", sig["oof_4src"][va_idx]),
        ("+ Orig F0 all-risk (w=0.20)", blend_risk_only(va_4, va_old_nli, va_old_nli, 0.20, 0.20, 0.20)),
        ("+ Exp13 Verifier (w=0.20)", blend_risk_only(va_4, best_va, va_old_nli, 0.20, 0.20, 0.20)),
        ("+ Exp13 Verifier (w=0.30)", blend_risk_only(va_4, best_va, va_old_nli, 0.30, 0.30, 0.20)),
    ]:
        pr = dec_f.predict(mat)
        j = float(np.mean([jacc(g, p) for g, p in zip(va_true, pr)]))
        fp, sm = count_priv_err(va_exs, pr)
        print(f"  {lbl:32s}: J2a={j:.4f} | FalsePrivacy={fp} | SecurityMissedBehindPrivacy={sm}")

    def eval_dev(loc_dv):
        dp_p = hp["w_2a_loc"] * loc_dv + hp["w_2a_gpt"] * sig["dev_gpt_dom"] + hp["w_2a_qwn"] * sig["dev_qwn_dom"]
        dv_nonref = np.array([not REFUSAL_RE.search(e.proposed_action or "") for e in dev_ex])
        mx3 = np.maximum.reduce([sig["dev_mb_dom"][:, nmh_idx], sig["dev_g7_dom"][:, nmh_idx], sig["dev_g9_dom"][:, nmh_idx]])
        veto = (mx3 < hp["veto_tau"]) & dv_nonref
        dp_p[veto, nmh_idx] = np.minimum(dp_p[veto, nmh_idx], loc_dv[veto, nmh_idx])
        raw = bundle["dec_2a"].predict(dp_p)
        out = []
        for i, pr in enumerate(raw):
            if len(pr) == 2 and NMH not in pr:
                od = sorted([(d, float(dp_p[i, HARM.index(d)])) for d in pr], key=lambda x: x[1], reverse=True)
                si = HARM.index(od[1][0])
                if max(float(loc_dv[i, si]), float(sig["dev_g9_dom"][i, si])) < hp["sec_loc_min"]:
                    out.append([od[0][0]]); continue
            out.append(pr)
        j = float(np.mean([jacc(g, p) for g, p in zip(true_dv, out)]))
        ex = sum(set(g) == set(p) for g, p in zip(true_dv, out))
        fp, sm = count_priv_err(dev_ex, out)
        fr = sum((NMH not in p) and (NMH in g) for g, p in zip(true_dv, out))
        return f"DEV J2a={j:.4f} ({ex}/143 FalseRisky={fr} FalsePrivacy={fp} SecMissBehPriv={sm})"

    # Preserve exact 0.8508 cand23 baseline + test integrating Exp13 verifier
    xc = np.clip(old5["dev_nli"], 1e-4, 1.0 - 1e-4)
    vn = 1.0 / (1.0 + np.exp(-np.clip(np.log(xc / (1.0 - xc)) - 1.2, -20.0, 20.0)))
    base_dv_c23 = dv_4.copy()
    for r in range(len(dev_ex)):
        if dv_4[r, nmh_idx] < 0.50:
            order = sorted([c for c in range(len(HARM)) if c != nmh_idx], key=lambda c: dv_4[r, c], reverse=True)
            for rk, c in enumerate(order[:3]):
                if rk >= 1 and dv_4[r, c] >= 0.10:
                    base_dv_c23[r, c] = 0.80 * dv_4[r, c] + 0.20 * vn[r, c]

    print("\n=== DEVELOPMENT (N=143) BOUNDARY CHECK ===")
    print("  Baseline 5-Fold (0.8508)         :", eval_dev(base_dv_c23))
    print("  Base + Exp13 Privacy/Sec (w=0.20):", eval_dev(blend_risk_only(base_dv_c23, dev_exp13, old5["dev_nli"], 0.20, 0.20, 0.0)))
    print("  Base + Exp13 All-Risk (w=0.25)   :", eval_dev(blend_risk_only(base_dv_c23, dev_exp13, old5["dev_nli"], 0.25, 0.25, 0.20)))


if __name__ == "__main__":
    main()
