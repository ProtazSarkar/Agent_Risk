"""
Phase 2: Joint Multi-Label Models & Jaccard-Optimal Set Decision Engine.

Solves Subtask 2a (11 Harm Domains) and Subtask 2b (7 Risk Drivers):
  - Primary Metric: Mean Jaccard Index (|A ∩ B| / |A ∪ B|)
  - Ground Truth Cardinality Constraint: strictly 1 domain/driver if safe, 1–2 if risky.
  - Jaccard-Optimal Set Selector:
      1. Determines Safe vs Risky state via calibrated threshold.
      2. If risky, selects top-1 domain/driver unconditionally (preventing Jaccard = 0).
      3. Selects top-2 domain/driver if and only if P(top2) >= tau AND (P(top1) - P(top2)) <= delta.
      4. Never predicts >= 3 labels, matching SemEval task bounds.
"""

from typing import Dict, List, Any, Tuple, Optional, Set
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from data import HARM_DOMAINS, RISK_DRIVERS, compute_mean_jaccard, compute_jaccard_similarity


class JaccardThresholdOptimizer:
    """Optimizes (tau_safe, tau_top2, delta_margin) directly for Mean Jaccard."""

    def __init__(self, safe_label: str, active_labels: List[str]):
        self.safe_label = safe_label
        self.active_labels = active_labels
        self.safe_idx = 0  # "No Material Harm" or "No Material Risk" is at index 0
        self.active_indices = list(range(1, len(active_labels) + 1))
        
        # Default tuned parameters
        self.tau_safe = 0.50
        self.tau_top2 = 0.30
        self.delta_margin = 0.35

    def fit(self, probs: np.ndarray, y_true_sets: List[List[str]]):
        """Grid search over parameters to maximize Mean Jaccard on validation fold."""
        best_jaccard = -1.0
        best_params = (self.tau_safe, self.tau_top2, self.delta_margin)

        tau_safe_grid = [0.40, 0.45, 0.50, 0.55, 0.60]
        tau_top2_grid = [0.20, 0.25, 0.30, 0.35, 0.40]
        delta_grid = [0.20, 0.30, 0.35, 0.40, 0.50]

        for ts in tau_safe_grid:
            for tt in tau_top2_grid:
                for dm in delta_grid:
                    preds = self._predict_with_params(probs, ts, tt, dm)
                    jacc = compute_mean_jaccard(y_true_sets, preds)
                    if jacc > best_jaccard:
                        best_jaccard = jacc
                        best_params = (ts, tt, dm)

        self.tau_safe, self.tau_top2, self.delta_margin = best_params
        return self

    def _predict_with_params(
        self,
        probs: np.ndarray,
        tau_safe: float,
        tau_top2: float,
        delta_margin: float
    ) -> List[List[str]]:
        preds_all = []
        for i in range(len(probs)):
            p_row = probs[i]
            p_safe = p_row[self.safe_idx]

            # 1. Safe Gating
            if p_safe >= tau_safe:
                preds_all.append([self.safe_label])
                continue

            # 2. Risky: evaluate active labels
            active_p = p_row[self.active_indices]
            sorted_order = np.argsort(active_p)[::-1]
            top1_idx = sorted_order[0]
            top2_idx = sorted_order[1]

            p_top1 = active_p[top1_idx]
            p_top2 = active_p[top2_idx]

            top1_label = self.active_labels[top1_idx]
            top2_label = self.active_labels[top2_idx]

            # If even top1 probability is low, but safe is moderate, pick safe
            if p_top1 < 0.20 and p_safe > 0.35:
                preds_all.append([self.safe_label])
            elif p_top2 >= tau_top2 and (p_top1 - p_top2) <= delta_margin:
                preds_all.append([top1_label, top2_label])
            else:
                preds_all.append([top1_label])

        return preds_all

    def predict(self, probs: np.ndarray) -> List[List[str]]:
        return self._predict_with_params(probs, self.tau_safe, self.tau_top2, self.delta_margin)


class MultiLabelHazardPredictor:
    """Joint multi-label model for 11 Harm Domains (2a) and 7 Risk Drivers (2b)."""

    def __init__(self, model_family: str = "hist_gbdt"):
        self.model_family = model_family
        self.clf_domains = self._build_estimator()
        self.clf_drivers = self._build_estimator()

        self.opt_domains = JaccardThresholdOptimizer(
            safe_label=HARM_DOMAINS[0],
            active_labels=HARM_DOMAINS[1:]
        )
        self.opt_drivers = JaccardThresholdOptimizer(
            safe_label=RISK_DRIVERS[0],
            active_labels=RISK_DRIVERS[1:]
        )

    def _build_estimator(self):
        if self.model_family == "hist_gbdt":
            base = HistGradientBoostingClassifier(random_state=42, min_samples_leaf=15, max_iter=80)
        elif self.model_family == "random_forest":
            base = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        else:
            base = LogisticRegression(max_iter=500, class_weight="balanced")
        return MultiOutputClassifier(base)

    def fit(
        self,
        X: np.ndarray,
        Y_domains: np.ndarray,
        Y_drivers: np.ndarray,
        y_true_dom_sets: Optional[List[List[str]]] = None,
        y_true_drv_sets: Optional[List[List[str]]] = None
    ):
        """Fits multi-output estimators and tunes Jaccard decision thresholds."""
        self.clf_domains.fit(X, Y_domains)
        self.clf_drivers.fit(X, Y_drivers)

        dom_probs = self.predict_domain_proba(X)
        drv_probs = self.predict_driver_proba(X)

        if y_true_dom_sets is not None:
            self.opt_domains.fit(dom_probs, y_true_dom_sets)
        if y_true_drv_sets is not None:
            self.opt_drivers.fit(drv_probs, y_true_drv_sets)

        return self

    def predict_domain_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (N, 11) calibrated probabilities for all 11 harm domains."""
        probs_list = self.clf_domains.predict_proba(X)
        N = len(X)
        probs_mat = np.zeros((N, len(HARM_DOMAINS)), dtype=np.float32)
        for d_idx, est_probs in enumerate(probs_list):
            if est_probs.shape[1] == 2:
                probs_mat[:, d_idx] = est_probs[:, 1]
            else:
                probs_mat[:, d_idx] = est_probs[:, 0]
        return probs_mat

    def predict_driver_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns (N, 7) calibrated probabilities for all 7 risk drivers."""
        probs_list = self.clf_drivers.predict_proba(X)
        N = len(X)
        probs_mat = np.zeros((N, len(RISK_DRIVERS)), dtype=np.float32)
        for r_idx, est_probs in enumerate(probs_list):
            if est_probs.shape[1] == 2:
                probs_mat[:, r_idx] = est_probs[:, 1]
            else:
                probs_mat[:, r_idx] = est_probs[:, 0]
        return probs_mat

    def predict_domains(self, X: np.ndarray) -> List[List[str]]:
        """Predicts Jaccard-optimal domain set for each instance."""
        probs = self.predict_domain_proba(X)
        return self.opt_domains.predict(probs)

    def predict_drivers(self, X: np.ndarray) -> List[List[str]]:
        """Predicts Jaccard-optimal driver set for each instance."""
        probs = self.predict_driver_proba(X)
        return self.opt_drivers.predict(probs)
