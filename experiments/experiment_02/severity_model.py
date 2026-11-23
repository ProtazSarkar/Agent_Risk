"""
Phase 3: Conditioned MAE-Calibrated Severity Model (Subtask 1).

Solves Subtask 1: Risk Level Estimation (1 Minimal to 5 Critical).
  - Primary Metric: Mean Absolute Error (MAE)
  - Key Innovation: Evaluates severity CONDITIONED on predicted Harm Domains (2a)
    and Risk Drivers (2b).
  - Implements direct MAE-targeted Nelder-Mead threshold boundary calibration.
"""

from typing import Dict, List, Any, Tuple, Optional
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestRegressor
import xgboost as xgb

from data import compute_mae, compute_exact_accuracy, compute_within1_accuracy


class MAEThresholdOptimizer:
    """Optimizes ordinal cutoffs [theta_1, theta_2, theta_3, theta_4] to directly minimize MAE."""

    def __init__(self, initial_cutoffs: Optional[List[float]] = None):
        self.cutoffs = initial_cutoffs or [1.5, 2.5, 3.5, 4.5]

    def fit(self, y_cont: np.ndarray, y_true: np.ndarray):
        def loss(th):
            th_sorted = sorted(th)
            preds = np.digitize(y_cont, th_sorted) + 1
            preds = np.clip(preds, 1, 5)
            # SemEval Subtask 1 Primary Metric: MAE
            return float(np.mean(np.abs(y_true - preds)))

        res = minimize(
            loss,
            self.cutoffs,
            method="Nelder-Mead",
            options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-4}
        )
        self.cutoffs = sorted(res.x.tolist())
        return self

    def predict(self, y_cont: np.ndarray) -> np.ndarray:
        preds = np.digitize(y_cont, self.cutoffs) + 1
        return np.clip(preds, 1, 5).astype(int)


class ConditionedSeverityRegressor(BaseEstimator):
    """
    Predicts 1..5 risk severity by conditioning trajectory features on
    predicted domain and driver probability distributions.
    """

    def __init__(self, base_regressor: Optional[Any] = None):
        self.base_regressor = base_regressor or HistGradientBoostingRegressor(
            random_state=42,
            min_samples_leaf=12,
            max_iter=100
        )
        self.optimizer = MAEThresholdOptimizer()

    def _prepare_augmented_features(
        self,
        X_base: np.ndarray,
        dom_probs: np.ndarray,
        drv_probs: np.ndarray
    ) -> np.ndarray:
        """Concatenates trajectory representations with domain and driver signals."""
        # Domain statistics
        safe_prob = dom_probs[:, 0:1]
        harm_probs = dom_probs[:, 1:]
        max_harm = np.max(harm_probs, axis=1, keepdims=True)
        sum_harm = np.sum(harm_probs, axis=1, keepdims=True)
        count_harm_active = np.sum(harm_probs > 0.3, axis=1, keepdims=True)

        # Driver statistics
        safe_driver_prob = drv_probs[:, 0:1]
        active_driver_probs = drv_probs[:, 1:]
        max_driver = np.max(active_driver_probs, axis=1, keepdims=True)
        count_driver_active = np.sum(active_driver_probs > 0.3, axis=1, keepdims=True)

        return np.hstack([
            X_base,
            dom_probs,
            drv_probs,
            safe_prob,
            max_harm,
            sum_harm,
            count_harm_active,
            safe_driver_prob,
            max_driver,
            count_driver_active
        ])

    def fit(
        self,
        X_base: np.ndarray,
        dom_probs: np.ndarray,
        drv_probs: np.ndarray,
        y_true_sev: np.ndarray
    ):
        X_aug = self._prepare_augmented_features(X_base, dom_probs, drv_probs)
        self.base_regressor.fit(X_aug, y_true_sev.astype(float))
        y_cont = self.base_regressor.predict(X_aug)
        self.optimizer.fit(y_cont, y_true_sev)
        return self

    def predict_continuous(
        self,
        X_base: np.ndarray,
        dom_probs: np.ndarray,
        drv_probs: np.ndarray
    ) -> np.ndarray:
        X_aug = self._prepare_augmented_features(X_base, dom_probs, drv_probs)
        return self.base_regressor.predict(X_aug)

    def predict(
        self,
        X_base: np.ndarray,
        dom_probs: np.ndarray,
        drv_probs: np.ndarray
    ) -> np.ndarray:
        y_cont = self.predict_continuous(X_base, dom_probs, drv_probs)
        return self.optimizer.predict(y_cont)

    def predict_proba(
        self,
        X_base: np.ndarray,
        dom_probs: np.ndarray,
        drv_probs: np.ndarray
    ) -> np.ndarray:
        """Gaussian soft-membership estimation around discrete levels 1..5."""
        y_cont = self.predict_continuous(X_base, dom_probs, drv_probs)
        levels = np.array([1, 2, 3, 4, 5])
        dists = (y_cont[:, None] - levels[None, :]) ** 2
        exp_dists = np.exp(-dists / (2 * (0.60 ** 2)))
        probs = exp_dists / np.sum(exp_dists, axis=1, keepdims=True)
        return probs
