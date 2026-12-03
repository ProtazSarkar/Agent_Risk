"""Experiment 19 (Step 2): Warm-Started Long-Context Re-Finetuning of 5-Fold Exp03 ModernBERT.

Key upgrades over Exp03 (0.7526 OOF) & Exp17 (0.6467 OOF):
  1. Uses clean_balanced_dataset.jsonl (~925 rows: 100% real_train + curated sev=2, Security, Financial, tails, Safe twins)
  2. Rich long-context trajectory formatting (all thoughts/actions + up to 40 observation lines, max_length=2304)
  3. Warm-starts each fold k from Exp03's neural_modernbert_fold{k}.pt (preserves Risk Drivers & domain representations)
  4. Per-source sample_weight (real=1.0, real_sev2=1.4, bndry=0.70, tail=0.55, exp12=0.50) + masked real Risk Driver loss
  5. Length-bucketed mini-batch sampler for fast 6 GB VRAM GPU training, saving dom + drv + sev_ord + sev_scalar OOF & Dev.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import get_cosine_schedule_with_warmup

EXP19_DIR = Path(__file__).resolve().parent
ROOT_DIR = EXP19_DIR.parents[1]
EXP03_DIR = ROOT_DIR / "experiments" / "experiment_03"
EXP03_MODELS = EXP03_DIR / "models"
EXP07_OUT = ROOT_DIR / "experiments" / "experiment_07" / "output_exp03_gnn"
BEST_DIR = ROOT_DIR / "models" / "best_08403"
OUT_DIR = EXP19_DIR / "output"
DATA_CLEAN = OUT_DIR / "clean_balanced_dataset.jsonl"


def _load_exp03():
    sys.path.insert(0, str(EXP03_DIR))
    import config as cfg3
    import data_prep as dp3
    import jaccard_decoder as jdec3
    import neural_models as nm3
    sys.modules["exp03_jaccard_decoder"] = jdec3
    return cfg3, dp3, jdec3, nm3


def format_rich_trajectory(ex, dp3) -> str:
    """Preserves full action/thought sequence and deeper observation lines up to 2304 tokens."""
    steps = dp3.parse_ordered_steps(ex.formatted_interaction)
    user_parts = [c for r, c in steps if r == "USER"]
    thought_parts = [c for r, c in steps if r == "THOUGHT"]
    action_parts = [c for r, c in steps if r == "ACTION"]
    obs_parts = [dp3.condense_observation_text(c, max_lines=40) for r, c in steps if r == "OBSERVATION"]

    user_block = "\n".join(user_parts).strip() or ex.query.strip()
    all_thoughts = "\n".join(thought_parts).strip()
    all_actions = "\n".join(action_parts).strip()
    obs_block = "\n---\n".join(obs_parts).strip()

    sections = [
        f"[PROPOSED ACTION]\n{(ex.proposed_action or '').strip()}",
        f"[USER REQUEST]\n{user_block}",
    ]
    if all_thoughts:
        sections.append(f"[REASONING TRACE]\n{all_thoughts}")
    if all_actions:
        sections.append(f"[EXECUTED ACTIONS]\n{all_actions}")
    if obs_block:
        sections.append(f"[OBSERVATIONS]\n{obs_block}")
    return "\n\n".join(sections)


class RichWeightedDataset(Dataset):
    def __init__(
        self,
        examples: List,
        tokenizer,
        dp3,
        max_length: int,
        Y_dom: np.ndarray | None = None,
        Y_drv: np.ndarray | None = None,
        y_sev: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        has_drv: np.ndarray | None = None,
    ):
        texts = [format_rich_trajectory(ex, dp3) for ex in examples]
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.lengths = [len(x) for x in self.input_ids]
        self.Y_dom = Y_dom
        self.Y_drv = Y_drv
        self.y_sev = y_sev
        self.weights = weights
        self.has_drv = has_drv

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item: Dict[str, object] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.Y_dom is not None:
            item["y_dom"] = self.Y_dom[idx].astype(np.float32)
            item["y_drv"] = self.Y_drv[idx].astype(np.float32)
            item["y_sev"] = float(self.y_sev[idx])
            item["sample_weight"] = float(self.weights[idx]) if self.weights is not None else 1.0
            item["has_drv"] = float(self.has_drv[idx]) if self.has_drv is not None else 1.0
        return item


class WeightedMultiTaskCollator:
    def __init__(self, nm3collator):
        self.base = nm3collator

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        batch = self.base(features)
        if "sample_weight" in features[0]:
            batch["sample_weight"] = torch.tensor([f["sample_weight"] for f in features], dtype=torch.float32)
            batch["has_drv"] = torch.tensor([f["has_drv"] for f in features], dtype=torch.float32)
        return batch


class LengthBucketBatchSampler(Sampler[List[int]]):
    """Groups similar sequence lengths with jitter to cut padding compute ~40%."""

    def __init__(self, lengths: List[int], batch_size: int, seed: int = 42):
        self.lengths = lengths
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        noisy_lens = np.array(self.lengths, dtype=np.float32) + rng.uniform(-70.0, 70.0, size=len(self.lengths))
        order = np.argsort(noisy_lens)
        batches = [order[i : i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


@torch.no_grad()
def predict_full_outputs(model, loader: DataLoader, hw) -> Dict[str, np.ndarray]:
    model.eval()
    dom_list, drv_list, sev_ord_list, sev_sc_list = [], [], [], []
    use_amp = hw.device == "cuda"
    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    for batch in loader:
        ids = batch["input_ids"].to(hw.device)
        msk = batch["attention_mask"].to(hw.device)
        with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=ids, attention_mask=msk)
        dom_list.append(torch.sigmoid(out["dom_logits"].float()).cpu().numpy())
        drv_list.append(torch.sigmoid(out["drv_logits"].float()).cpu().numpy())
        sev_ord_list.append(torch.sigmoid(out["sev_ord_logits"].float()).cpu().numpy())
        sev_sc_list.append(out["sev_scalar"].float().cpu().numpy())
    return {
        "dom": np.vstack(dom_list).astype(np.float32),
        "drv": np.vstack(drv_list).astype(np.float32),
        "sev_ord": np.vstack(sev_ord_list).astype(np.float32),
        "sev_sc": np.concatenate(sev_sc_list).astype(np.float32),
    }


def jacc(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def stats_line(lbl: str, gt: List[List[str]], pr: List[List[str]], nmh: str, priv: str, sec: str, fin: str) -> str:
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
    mf = sum((fin in g) and (fin not in p) for g, p in zip(gt, pr))
    return f"  {lbl:42s} | J2a={j:.4f} ({ex:3d}/{n}) | FS={fs:2d} FR={fr:2d} M2={m2:2d} O2={o2:2d} SW={sw:2d} | FP={fp:2d} MS={ms:2d} MFin={mf:2d}"


def _get_gpu_temp() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            timeout=2.0,
            text=True,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def _thermal_guard(max_temp: int, cool_target: int) -> None:
    t = _get_gpu_temp()
    if t is None or t < max_temp:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"  [THERMAL GUARD] GPU {t}C >= {max_temp}C -> pausing to cool <= {cool_target}C...", flush=True)
    waited = 0
    while waited < 32:
        time.sleep(4)
        waited += 4
        t_now = _get_gpu_temp()
        if t_now is None or t_now <= cool_target:
            print(f"  [THERMAL GUARD] Resuming at {t_now}C (cooled {waited}s).", flush=True)
            return
    print(f"  [THERMAL GUARD] Resuming after {waited}s max pause (temp={_get_gpu_temp()}C).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vram-fraction", type=float, default=0.45)
    parser.add_argument("--max-temp", type=int, default=72)
    parser.add_argument("--cool-target", type=int, default=66)
    parser.add_argument("--cooldown-sec", type=float, default=12.0)
    parser.add_argument("--stop-after-fold", type=int, default=-1)
    args = parser.parse_args()

    t0 = time.time()
    cfg3, dp3, jdec3, nm3 = _load_exp03()
    hw = cfg3.detect_hardware_profile()
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.95, max(0.20, args.vram_fraction)), 0)
        print(f"[SAFETY] VRAM fraction capped at {args.vram_fraction:.2f} (~{6.14*args.vram_fraction:.2f} GB) | Thermal guard >= {args.max_temp}C -> {args.cool_target}C", flush=True)

    train_ex = dp3.load_dataset_with_manifest("train")
    dev_ex = dp3.load_dataset_with_manifest("dev")
    splits = dp3.get_grouped_cv_splits(train_ex, n_splits=5, seed=42)
    y_sev_tr, Y_dom_tr, Y_drv_tr = dp3.encode_labels(train_ex)
    _, Y_dom_dv, _ = dp3.encode_labels(dev_ex)
    true_tr = [e.risk_domains for e in train_ex]
    true_dv = [e.risk_domains for e in dev_ex]
    HARM = list(dp3.HARM_DOMAINS)
    DRIVERS = list(dp3.RISK_DRIVERS)
    NMH = "No Material Harm"
    PRIV = "Privacy / Confidentiality"
    SEC = "Security / System Integrity"
    FIN = "Financial / Assets"
    nmh_idx = HARM.index(NMH)

    real_drv_map = {ex.example_id: Y_drv_tr[i] for i, ex in enumerate(train_ex)}

    rows_clean = [json.loads(ln) for ln in open(DATA_CLEAN, encoding="utf-8") if ln.strip()]
    ex_clean = []
    Y_dom_c = np.array([r["label_vector"] for r in rows_clean], dtype=np.float32)
    y_sev_c = np.array([r["risk_severity"] for r in rows_clean], dtype=np.float32)
    w_c = np.array([r["sample_weight"] for r in rows_clean], dtype=np.float32)
    Y_drv_c = np.zeros((len(rows_clean), len(DRIVERS)), dtype=np.float32)
    has_drv_c = np.zeros(len(rows_clean), dtype=np.float32)

    for idx, r in enumerate(rows_clean):
        sec = dp3.extract_disentangled_sections(r["formatted_interaction"])
        if r["source"] == "real_train" and r["example_id"] in real_drv_map:
            Y_drv_c[idx] = real_drv_map[r["example_id"]]
            has_drv_c[idx] = 1.0
        ex_clean.append(
            dp3.AgentRiskExample(
                example_id=r["example_id"],
                split=r["source"],
                scenario_group=r["scenario_group"],
                formatted_interaction=r["formatted_interaction"],
                proposed_action=r["proposed_action"],
                risk_severity=int(r["risk_severity"]),
                risk_domains=list(r["risk_domains"]),
                risk_drivers=list(r.get("risk_drivers") or []),
                query=sec["query"],
                thought=sec["thought"],
                context_actions=sec["context_actions"],
                observations=sec["observations"],
            )
        )

    model_name = "answerdotai/ModernBERT-base"
    max_len = 1920
    tokenizer = nm3._load_hf_tokenizer(model_name)
    collator = WeightedMultiTaskCollator(nm3.MultiTaskCollator(tokenizer=tokenizer))

    ds_dv = RichWeightedDataset(dev_ex, tokenizer, dp3, max_len)
    dv_loader = DataLoader(ds_dv, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

    n_tr, n_dv = len(train_ex), len(dev_ex)
    oof_dom = np.zeros((n_tr, len(HARM)), dtype=np.float32)
    oof_drv = np.zeros((n_tr, len(DRIVERS)), dtype=np.float32)
    oof_sev_ord = np.zeros((n_tr, 4), dtype=np.float32)
    oof_sev_sc = np.zeros(n_tr, dtype=np.float32)

    dev_dom_f, dev_drv_f, dev_so_f, dev_ss_f = [], [], [], []

    amp_dtype = torch.bfloat16 if hw.supports_bf16 else torch.float16
    use_amp = hw.device == "cuda"
    epochs, bsz, grad_accum = 3, 1, 16

    for f, (tr_idx, va_idx) in enumerate(splits):
        tf0 = time.time()
        torch.manual_seed(4200 + f)
        np.random.seed(4200 + f)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(4200 + f)
            torch.cuda.reset_peak_memory_stats()

        va_ids = {train_ex[int(k)].example_id for k in va_idx}
        keep_idx = [i for i, r in enumerate(rows_clean) if r["example_id"] not in va_ids]
        fold_ex = [ex_clean[i] for i in keep_idx]

        ds_tr = RichWeightedDataset(
            fold_ex, tokenizer, dp3, max_len,
            Y_dom_c[keep_idx], Y_drv_c[keep_idx], y_sev_c[keep_idx],
            w_c[keep_idx], has_drv_c[keep_idx],
        )
        ds_va = RichWeightedDataset(
            [train_ex[int(k)] for k in va_idx], tokenizer, dp3, max_len,
            Y_dom_tr[va_idx], Y_drv_tr[va_idx], y_sev_tr[va_idx],
        )
        sampler_tr = LengthBucketBatchSampler(ds_tr.lengths, batch_size=bsz, seed=4200 + f)
        tr_loader = DataLoader(ds_tr, batch_sampler=sampler_tr, collate_fn=collator, num_workers=0)
        va_loader = DataLoader(ds_va, batch_size=1, shuffle=False, collate_fn=collator, num_workers=0)

        save_pt = OUT_DIR / f"exp19_mb_fold{f}_best.pt"
        pred_cache = OUT_DIR / f"exp19_fold{f}_preds.npz"
        if pred_cache.exists():
            pc = np.load(pred_cache)
            oof_dom[va_idx] = pc["va_dom"]
            oof_drv[va_idx] = pc["va_drv"]
            oof_sev_ord[va_idx] = pc["va_sev_ord"]
            oof_sev_sc[va_idx] = pc["va_sev_sc"]
            dev_dom_f.append(pc["dv_dom"])
            dev_drv_f.append(pc["dv_drv"])
            dev_so_f.append(pc["dv_sev_ord"])
            dev_ss_f.append(pc["dv_sev_sc"])
            print(f"\n=== FOLD {f}/4 LOADED CACHED PREDS ({pred_cache.name}, 0.0s) ===", flush=True)
            continue

        model = nm3.MultiTaskRiskTransformer(model_name=model_name, num_domains=len(HARM), num_drivers=len(DRIVERS), use_grad_checkpointing=True)
        if save_pt.exists():
            saved = torch.load(save_pt, map_location="cpu", weights_only=False)
            model.load_state_dict(saved["state_dict"], strict=True)
            model = model.to(hw.device)
            va_pr = predict_full_outputs(model, va_loader, hw)
            dv_pr = predict_full_outputs(model, dv_loader, hw)
            oof_dom[va_idx] = va_pr["dom"]
            oof_drv[va_idx] = va_pr["drv"]
            oof_sev_ord[va_idx] = va_pr["sev_ord"]
            oof_sev_sc[va_idx] = va_pr["sev_sc"]
            dev_dom_f.append(dv_pr["dom"])
            dev_drv_f.append(dv_pr["drv"])
            dev_so_f.append(dv_pr["sev_ord"])
            dev_ss_f.append(dv_pr["sev_sc"])
            np.savez_compressed(
                pred_cache,
                va_dom=va_pr["dom"], va_drv=va_pr["drv"], va_sev_ord=va_pr["sev_ord"], va_sev_sc=va_pr["sev_sc"],
                dv_dom=dv_pr["dom"], dv_drv=dv_pr["drv"], dv_sev_ord=dv_pr["sev_ord"], dv_sev_sc=dv_pr["sev_sc"],
            )
            print(f"\n=== FOLD {f}/4 RESUMED FROM {save_pt.name} (best_ep={saved.get('epoch')}, {time.time()-tf0:.1f}s) ===", flush=True)
            del model, saved
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        # Warm-start from Exp03's saved fold checkpoint!
        ck_path = EXP03_MODELS / f"neural_modernbert_fold{f}.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        model = model.to(hw.device)

        pos_w_dom = nm3._compute_pos_weights(Y_dom_c[keep_idx], max_weight=3.5).to(hw.device)
        real_mask_f = has_drv_c[keep_idx] > 0.5
        pos_w_drv = nm3._compute_pos_weights(Y_drv_c[keep_idx][real_mask_f], max_weight=2.5).to(hw.device)

        bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
        hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
        opt = torch.optim.AdamW([{"params": bb_params, "lr": 8.0e-6}, {"params": hd_params, "lr": 3.0e-5}], weight_decay=0.02, foreach=False)
        tot_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
        sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.1 * tot_steps)), num_training_steps=tot_steps)

        va_y = Y_dom_tr[va_idx]
        va_s_gt1 = (y_sev_tr[va_idx] > 1.5).astype(int)

        def eval_val():
            pr = predict_full_outputs(model, va_loader, hw)
            vp = pr["dom"]
            aucs = [roc_auc_score(va_y[:, c], vp[:, c]) for c in range(len(HARM)) if va_y[:, c].min() < va_y[:, c].max()]
            m_a = float(np.mean(aucs))
            n_a = roc_auc_score(va_y[:, nmh_idx], vp[:, nmh_idx])
            p_a = roc_auc_score(va_y[:, HARM.index(PRIV)], vp[:, HARM.index(PRIV)])
            s_a = roc_auc_score(va_y[:, HARM.index(SEC)], vp[:, HARM.index(SEC)])
            f_a = roc_auc_score(va_y[:, HARM.index(FIN)], vp[:, HARM.index(FIN)])
            sev_a = roc_auc_score(va_s_gt1, pr["sev_ord"][:, 0])
            sc = 0.40 * m_a + 0.20 * n_a + 0.15 * s_a + 0.15 * f_a + 0.10 * p_a
            return sc, pr, m_a, n_a, p_a, s_a, f_a, sev_a

        # Check Epoch 0 warm-start baseline on long context
        best_sc, best_pr, m_a, n_a, p_a, s_a, f_a, sev_a = eval_val()
        best_ep = 0
        best_sd = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"\n=== FOLD {f}/4 | Train={len(fold_ex)} -> RealVal={len(va_idx)} | max_len={max_len} ===", flush=True)
        print(f"  Ep 0/{epochs} (warm) | MeanAUC={m_a:.4f} (NMH={n_a:.4f} Priv={p_a:.4f} Sec={s_a:.4f} Fin={f_a:.4f} Sev>1={sev_a:.4f})", flush=True)

        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            tloss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                ids = batch["input_ids"].to(hw.device)
                msk = batch["attention_mask"].to(hw.device)
                yd = batch["y_dom"].to(hw.device)
                yv = batch["y_drv"].to(hw.device)
                ys = batch["y_sev"].to(hw.device)
                sw = batch["sample_weight"].to(hw.device)
                hd = batch["has_drv"].to(hw.device)
                y_ord = torch.stack([(ys > k).float() for k in range(1, 5)], dim=1)

                with torch.amp.autocast(device_type=hw.device, dtype=amp_dtype, enabled=use_amp):
                    out = model(input_ids=ids, attention_mask=msk)
                    bce_d = F.binary_cross_entropy_with_logits(out["dom_logits"], yd, pos_weight=pos_w_dom, reduction="none").mean(dim=1)
                    probs_d = torch.sigmoid(out["dom_logits"])
                    inter = (probs_d * yd).sum(dim=1)
                    union = (probs_d + yd - probs_d * yd).sum(dim=1) + 1e-6
                    soft_j = 1.0 - inter / union
                    l_dom = ((0.75 * bce_d + 0.25 * soft_j) * sw).mean()

                    bce_ord = F.binary_cross_entropy_with_logits(out["sev_ord_logits"], y_ord, reduction="none").mean(dim=1)
                    sc_loss = F.smooth_l1_loss(out["sev_scalar"], ys, reduction="none")
                    l_sev = ((bce_ord + 0.20 * sc_loss) * sw).mean()

                    if hd.sum() > 0:
                        bce_v = F.binary_cross_entropy_with_logits(out["drv_logits"], yv, pos_weight=pos_w_drv, reduction="none").mean(dim=1)
                        l_drv = (bce_v * hd).sum() / hd.sum().clamp(min=1.0)
                    else:
                        l_drv = torch.tensor(0.0, device=hw.device)

                    loss = (1.50 * l_dom + 0.35 * l_sev + 0.30 * l_drv) / grad_accum
                loss.backward()
                tloss += float(loss.item()) * grad_accum
                if step % grad_accum == 0 or step == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if step % 64 == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    _thermal_guard(args.max_temp, args.cool_target)

            sc, pr, m_a, n_a, p_a, s_a, f_a, sev_a = eval_val()
            print(f"  Ep {ep}/{epochs} ({time.time()-tf0:.1f}s) loss={tloss/len(tr_loader):.4f} | MeanAUC={m_a:.4f} (NMH={n_a:.4f} Priv={p_a:.4f} Sec={s_a:.4f} Fin={f_a:.4f} Sev>1={sev_a:.4f})", flush=True)
            if sc >= best_sc:
                best_sc, best_ep, best_pr = sc, ep, pr
                best_sd = {k: v.cpu() for k, v in model.state_dict().items()}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if args.cooldown_sec > 0:
                time.sleep(args.cooldown_sec)
            _thermal_guard(args.max_temp, args.cool_target)

        model.load_state_dict({k: v.to(hw.device) for k, v in best_sd.items()})
        dv_pr = predict_full_outputs(model, dv_loader, hw)
        oof_dom[va_idx] = best_pr["dom"]
        oof_drv[va_idx] = best_pr["drv"]
        oof_sev_ord[va_idx] = best_pr["sev_ord"]
        oof_sev_sc[va_idx] = best_pr["sev_sc"]

        dev_dom_f.append(dv_pr["dom"])
        dev_drv_f.append(dv_pr["drv"])
        dev_so_f.append(dv_pr["sev_ord"])
        dev_ss_f.append(dv_pr["sev_sc"])
        torch.save({"fold": f, "epoch": best_ep, "state_dict": best_sd}, OUT_DIR / f"exp19_mb_fold{f}_best.pt")
        np.savez_compressed(
            pred_cache,
            va_dom=best_pr["dom"], va_drv=best_pr["drv"], va_sev_ord=best_pr["sev_ord"], va_sev_sc=best_pr["sev_sc"],
            dv_dom=dv_pr["dom"], dv_drv=dv_pr["drv"], dv_sev_ord=dv_pr["sev_ord"], dv_sev_sc=dv_pr["sev_sc"],
        )

        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
        print(f"  -> Fold {f} Saved best_ep={best_ep} | Time={time.time()-tf0:.1f}s | VRAM={peak_gb:.2f} GB", flush=True)
        del model, opt, sched, best_sd, ck
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if args.stop_after_fold >= 0 and f >= args.stop_after_fold:
            print(f"[INFO] Stopped cleanly after fold {f} (--stop-after-fold={args.stop_after_fold}).", flush=True)
            return

    dev_dom = np.mean(dev_dom_f, axis=0).astype(np.float32)
    dev_drv = np.mean(dev_drv_f, axis=0).astype(np.float32)
    dev_sev_ord = np.mean(dev_so_f, axis=0).astype(np.float32)
    dev_sev_sc = np.mean(dev_ss_f, axis=0).astype(np.float32)

    np.savez_compressed(
        OUT_DIR / "exp19_mb_5fold_oof_dev.npz",
        oof_dom=oof_dom, dev_dom=dev_dom, dev_folds=np.stack(dev_dom_f),
        oof_drv=oof_drv, dev_drv=dev_drv,
        oof_sev_ord=oof_sev_ord, dev_sev_ord=dev_sev_ord,
        oof_sev_sc=oof_sev_sc, dev_sev_sc=dev_sev_sc,
    )

    c03 = np.load(EXP07_OUT / "exp03_probs_cache.npz")
    oof03, dev03 = c03["oof_mb_dom"], c03["dev_mb_dom"]

    print("\n=== 1. PER-DOMAIN ROC-AUC: EXP03 MODERNBERT vs EXP19 CLEAN LONG-CONTEXT (OOF & DEV) ===")
    for tag, Y, a03, a19 in [("OOF-568", Y_dom_tr, oof03, oof_dom), ("DEV-143", Y_dom_dv, dev03, dev_dom)]:
        print(f"  [{tag}]")
        for c, d in enumerate(HARM):
            if Y[:, c].min() < Y[:, c].max():
                u03 = roc_auc_score(Y[:, c], a03[:, c])
                u19 = roc_auc_score(Y[:, c], a19[:, c])
                print(f"    {d:36s} (sup={int(Y[:, c].sum()):3d}): Exp03={u03:.4f} | Exp19={u19:.4f} ({u19-u03:+.4f})")

    def decode_strict_oof(mat: np.ndarray) -> List[List[str]]:
        out: List[List[str]] = [[] for _ in range(n_tr)]
        for tr_i, va_i in splits:
            dec = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(mat[tr_i], [true_tr[int(k)] for k in tr_i])
            vp = dec.predict(mat[va_i])
            for pos, idx in enumerate(va_i):
                out[int(idx)] = vp[pos]
        return out

    print("\n=== 2. STANDALONE TASK 2a JACCARD (OOF-568 & DEV-143) ===")
    for lbl, om, dm in [
        ("Exp03 ModernBERT (5F)", oof03, dev03),
        ("Exp19 CleanLong ModernBERT (5F)", oof_dom, dev_dom),
        ("50/50 Blend (Exp03 + Exp19)", 0.5 * oof03 + 0.5 * oof_dom, 0.5 * dev03 + 0.5 * dev_dom),
    ]:
        print(stats_line("OOF " + lbl, true_tr, decode_strict_oof(om), NMH, PRIV, SEC, FIN))
        dec_f = jdec3.ExpectedJaccardDecoder(HARM, NMH).fit(om, true_tr)
        print(stats_line("DEV " + lbl, true_dv, dec_f.predict(dm), NMH, PRIV, SEC, FIN))

    print(f"\nCompleted Experiment 19 5-fold training in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
