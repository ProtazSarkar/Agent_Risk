"""Cleanly loads and runs Experiment 03 models without sys.modules name collisions."""

import sys
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np

from config import EXP_03_BUNDLE_PATH, EXP_03_DIR
from rag_retriever import AgentRiskExample


def _run_in_exp03_namespace(fn):
    """Temporarily isolates Experiment 03 module imports from Experiment 04's namespace."""
    colliding = ("config", "data_prep", "tabular_models", "jaccard_decoder", "neural_models")
    saved_mods = {k: sys.modules.pop(k) for k in colliding if k in sys.modules}
    saved_path = list(sys.path)
    sys.path.insert(0, str(EXP_03_DIR))
    try:
        return fn()
    finally:
        for k in colliding:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def load_exp03_oof_arrays(n_train: int, splits, n_domains: int, n_drivers: int) -> Dict[str, Dict[str, np.ndarray]]:
    """Loads 5-fold ModernBERT OOF caches and runs Tabular OOF inference from Experiment 03."""
    def _inner():
        import data_prep as dp3
        bundle = joblib.load(EXP_03_BUNDLE_PATH)
        train_ex3 = dp3.load_dataset_with_manifest("train")
        tab_models = bundle["tabular_models"]
        backbone_key = bundle.get("backbone_key", "modernbert")
        models_dir = EXP_03_DIR / "models"

        tab_dom = np.zeros((n_train, n_domains), dtype=np.float32)
        tab_drv = np.zeros((n_train, n_drivers), dtype=np.float32)
        tab_sev = np.zeros(n_train, dtype=np.float32)

        neu_dom = np.zeros((n_train, n_domains), dtype=np.float32)
        neu_drv = np.zeros((n_train, n_drivers), dtype=np.float32)
        neu_sev = np.zeros(n_train, dtype=np.float32)

        for fold_idx, (_, val_idx) in enumerate(splits):
            val_ex = [train_ex3[i] for i in val_idx]
            if fold_idx < len(tab_models):
                vp = tab_models[fold_idx].predict_probs(val_ex)
                tab_dom[val_idx] = vp["domain_probs"]
                tab_drv[val_idx] = vp["driver_probs"]
                tab_sev[val_idx] = vp["severity_cont"]

            oof_npz = models_dir / f"neural_{backbone_key}_fold{fold_idx}_oof.npz"
            if oof_npz.exists():
                arr = np.load(oof_npz)
                neu_dom[val_idx] = arr["domain_probs"]
                neu_drv[val_idx] = arr["driver_probs"]
                neu_sev[val_idx] = arr["severity_cont"]

        return {
            "tabular": {"domain_probs": tab_dom, "driver_probs": tab_drv, "severity_cont": tab_sev},
            "modernbert": {"domain_probs": neu_dom, "driver_probs": neu_drv, "severity_cont": neu_sev},
        }

    return _run_in_exp03_namespace(_inner)


def infer_exp03_on_examples(examples: List[AgentRiskExample]) -> Dict[str, Dict[str, np.ndarray]]:
    """Runs Experiment 03 Tabular + 5-fold ModernBERT inference on arbitrary inputs."""
    def _inner():
        import config as cfg3
        import data_prep as dp3
        import neural_models as nm3

        cfg3.configure_cuda_allocator()
        hw = cfg3.detect_hardware_profile()
        bundle = joblib.load(EXP_03_BUNDLE_PATH)

        ex3 = [
            dp3.AgentRiskExample(
                example_id=e.example_id,
                split=e.split,
                scenario_group=e.scenario_group,
                formatted_interaction=e.formatted_interaction,
                proposed_action=e.proposed_action,
                risk_severity=e.risk_severity,
                risk_domains=list(e.risk_domains),
                risk_drivers=list(e.risk_drivers),
                query=e.query,
                thought=e.thought,
                context_actions=e.context_actions,
                observations=e.observations,
            )
            for e in examples
        ]

        tab_models = bundle["tabular_models"]
        tab_probs = {
            "domain_probs": np.mean([m.predict_probs(ex3)["domain_probs"] for m in tab_models], axis=0),
            "driver_probs": np.mean([m.predict_probs(ex3)["driver_probs"] for m in tab_models], axis=0),
            "severity_cont": np.mean([m.predict_probs(ex3)["severity_cont"] for m in tab_models], axis=0),
        }

        ckpt_paths = [Path(p) for p in bundle["neural_ckpt_paths"] if Path(p).exists()]
        neu_probs = nm3.infer_neural_checkpoints(ckpt_paths, ex3, hw)
        return {"tabular": tab_probs, "modernbert": neu_probs}

    return _run_in_exp03_namespace(_inner)
