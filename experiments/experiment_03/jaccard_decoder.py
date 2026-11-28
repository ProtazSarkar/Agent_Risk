"""
Expected-Jaccard Optimal Set Decoder (2a & 2b) and MAE Ordinal Calibrator (1).

Instead of greedy thresholding, exploits the exact task structure:
  - Task 2a has only 56 valid label sets (1 safe + 10 singletons + 45 pairs).
  - Task 2b has only 22 valid label sets (1 safe + 6 singletons + 15 pairs).
Computes induced set probabilities over all valid sets and chooses the exact set S
that maximizes expected Jaccard similarity E[J(Y, S)], with OOF coordinate calibration.
"""

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize


def _build_valid_sets(labels: Sequence[str], safe_label: str) -> Tuple[List[Tuple[int, ...]], np.ndarray]:
    """Enumerates all valid 1-or-2-label index tuples and precomputes the pairwise Jaccard matrix."""
    safe_idx = labels.index(safe_label)
    active = [i for i in range(len(labels)) if i != safe_idx]
    sets: List[Tuple[int, ...]] = [(safe_idx,)]
    sets.extend((i,) for i in active)
    sets.extend((i, j) for i, j in combinations(active, 2))

    m = len(sets)
    jaccard_mat = np.zeros((m, m), dtype=np.float64)
    frozen = [frozenset(s) for s in sets]
    for i in range(m):
        for j in range(i, m):
            inter = len(frozen[i] & frozen[j])
            union = len(frozen[i] | frozen[j])
            val = inter / union if union else 1.0
            jaccard_mat[i, j] = val
            jaccard_mat[j, i] = val
    return sets, jaccard_mat


class ExpectedJaccardDecoder:
    """Calibrates class scores on OOF predictions and decodes via Expected Jaccard maximization."""

    def __init__(self, labels: Sequence[str], safe_label: str):
        self.labels = list(labels)
        self.safe_label = safe_label
        self.safe_idx = self.labels.index(safe_label)
        self.valid_sets, self.jaccard_mat = _build_valid_sets(self.labels, self.safe_label)
        self.set_to_idx = {frozenset(s): idx for idx, s in enumerate(self.valid_sets)}

        # Calibrated decoding parameters (fitted on OOF only)
        self.class_bias = np.zeros(len(self.labels), dtype=np.float64)
        self.safe_threshold = 0.50
        self.pair_bonus = -0.35
        self.temperature = 1.0
        self.cooc_pmi = np.zeros((len(self.labels), len(self.labels)), dtype=np.float64)
        self.cooc_weight = 0.0

    def _compute_pmi(self, y_true_sets: List[List[str]]) -> np.ndarray:
        """Computes smoothed log co-occurrence PMI between active label pairs from training/OOF."""
        K = len(self.labels)
        label_to_i = {lbl: idx for idx, lbl in enumerate(self.labels)}
        counts = np.ones(K, dtype=np.float64)
        pair_counts = np.ones((K, K), dtype=np.float64) * 0.25
        total_pairs = 0.0

        for row in y_true_sets:
            idxs = [label_to_i[lbl] for lbl in row if lbl in label_to_i]
            for idx in idxs:
                counts[idx] += 1.0
            if len(idxs) == 2:
                a, b = idxs[0], idxs[1]
                pair_counts[a, b] += 1.0
                pair_counts[b, a] += 1.0
                total_pairs += 1.0

        n_docs = max(1.0, len(y_true_sets) + K)
        p_single = counts / n_docs
        pmi = np.zeros((K, K), dtype=np.float64)
        denom_pairs = max(1.0, total_pairs + K * 0.25)
        for a in range(K):
            for b in range(K):
                if a != b and a != self.safe_idx and b != self.safe_idx:
                    p_ab = pair_counts[a, b] / denom_pairs
                    pmi[a, b] = float(np.clip(np.log(max(1e-6, p_ab / (p_single[a] * p_single[b]))), -2.0, 2.0))
        return pmi

    def _set_distribution(self, probs: np.ndarray) -> np.ndarray:
        """Maps (N, K) class probabilities to (N, M) probabilities over all valid sets."""
        eps = 1e-6
        p = np.clip(probs.astype(np.float64), eps, 1.0 - eps)
        logits = (np.log(p / (1.0 - p)) + self.class_bias[None, :]) / max(0.25, self.temperature)

        # Safe probability (index 0)
        p_safe = 1.0 / (1.0 + np.exp(-logits[:, self.safe_idx]))
        hard_safe = probs[:, self.safe_idx] >= self.safe_threshold

        # Score every active set S in valid_sets[1:]
        N = len(probs)
        M = len(self.valid_sets)
        active_scores = np.zeros((N, M - 1), dtype=np.float64)

        for col_idx, tup in enumerate(self.valid_sets[1:]):
            if len(tup) == 1:
                a = tup[0]
                active_scores[:, col_idx] = logits[:, a]
            else:
                a, b = tup
                active_scores[:, col_idx] = (
                    logits[:, a] + logits[:, b] + self.pair_bonus + self.cooc_weight * self.cooc_pmi[a, b]
                )

        # Softmax over active sets
        active_scores -= np.max(active_scores, axis=1, keepdims=True)
        exp_act = np.exp(active_scores)
        p_active = exp_act / np.sum(exp_act, axis=1, keepdims=True)

        p_sets = np.zeros((N, M), dtype=np.float64)
        p_sets[:, 0] = p_safe
        p_sets[:, 1:] = (1.0 - p_safe[:, None]) * p_active
        p_sets[hard_safe, 0] = 1.0
        p_sets[hard_safe, 1:] = 0.0
        return p_sets

    def _decode_with_current(self, probs: np.ndarray) -> List[List[str]]:
        p_sets = self._set_distribution(probs)
        expected_j = p_sets @ self.jaccard_mat
        best_cols = np.argmax(expected_j, axis=1)
        return [[self.labels[i] for i in self.valid_sets[c]] for c in best_cols]

    def _score_mean_jaccard(self, y_true_sets: List[List[str]], probs: np.ndarray) -> float:
        preds = self._decode_with_current(probs)
        total = 0.0
        for t, p in zip(y_true_sets, preds):
            st, sp = set(t), set(p)
            total += len(st & sp) / len(st | sp)
        return total / max(1, len(y_true_sets))

    def fit(self, oof_probs: np.ndarray, y_true_sets: List[List[str]], min_support_for_bias: int = 8, prior_reg: float = 0.08) -> "ExpectedJaccardDecoder":
        """Fits decoder hyperparameters on OOF probabilities directly maximizing Mean Jaccard."""
        self.cooc_pmi = self._compute_pmi(y_true_sets)

        true_safe_rate = sum(1 for r in y_true_sets if self.safe_label in r) / max(1, len(y_true_sets))
        true_pair_rate = sum(1 for r in y_true_sets if len(r) == 2) / max(1, len(y_true_sets))

        # Count label supports so we never overfit ultra-rare labels (e.g., support=1..3)
        support = np.zeros(len(self.labels), dtype=int)
        lbl2idx = {lbl: idx for idx, lbl in enumerate(self.labels)}
        for row in y_true_sets:
            for lbl in row:
                if lbl in lbl2idx:
                    support[lbl2idx[lbl]] += 1

        def _objective() -> Tuple[float, float]:
            preds = self._decode_with_current(oof_probs)
            total = 0.0
            n_safe, n_pair = 0, 0
            for t, p in zip(y_true_sets, preds):
                st, sp = set(t), set(p)
                total += len(st & sp) / len(st | sp)
                if self.safe_label in sp:
                    n_safe += 1
                if len(sp) == 2:
                    n_pair += 1
            jacc = total / max(1, len(y_true_sets))
            reg = prior_reg * (
                abs(n_safe / max(1, len(y_true_sets)) - true_safe_rate)
                + abs(n_pair / max(1, len(y_true_sets)) - true_pair_rate)
            )
            return jacc - reg, jacc

        # 1. Grid search global parameters (bounded away from degenerate corners)
        best_obj = -1e9
        best_score = -1.0
        best_global = (0.52, 0.0, 1.0, 0.0)
        for ts in [0.48, 0.50, 0.52, 0.54, 0.56, 0.58]:
            for pb in [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6]:
                for temp in [0.75, 1.0, 1.25]:
                    for cw in [0.0, 0.25]:
                        self.safe_threshold = ts
                        self.pair_bonus = pb
                        self.temperature = temp
                        self.cooc_weight = cw
                        obj, jacc = _objective()
                        if obj > best_obj:
                            best_obj = obj
                            best_score = jacc
                            best_global = (ts, pb, temp, cw)

        self.safe_threshold, self.pair_bonus, self.temperature, self.cooc_weight = best_global

        # 2. Regularized coordinate ascent on per-class biases for well-supported classes
        for _ in range(2):
            for k in range(len(self.labels)):
                if support[k] < min_support_for_bias:
                    continue
                cur_b = self.class_bias[k]
                best_b = cur_b
                for cand in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]:
                    self.class_bias[k] = cand
                    obj, jacc = _objective()
                    sc = obj - 1e-4 * abs(cand)
                    if sc > best_obj + 1e-6:
                        best_obj = sc
                        best_score = jacc
                        best_b = cand
                self.class_bias[k] = best_b
        return self

    def predict(self, probs: np.ndarray) -> List[List[str]]:
        return self._decode_with_current(probs)


class OrdinalSeverityCalibrator:
    """Calibrates continuous / expected severity scores into 1..5 maximizing exact MAE."""

    def __init__(self, initial_cutoffs: Optional[List[float]] = None):
        self.cutoffs = initial_cutoffs or [1.5, 2.5, 3.5, 4.5]

    @staticmethod
    def expected_from_ordinal_probs(cum_probs: np.ndarray) -> np.ndarray:
        """Converts P(Y > 1..4) cumulative probabilities to continuous expected severity in [1, 5]."""
        return 1.0 + np.sum(np.clip(cum_probs, 0.0, 1.0), axis=1)

    def fit(self, cont_scores: np.ndarray, y_true: np.ndarray) -> "OrdinalSeverityCalibrator":
        best_cutoffs = list(self.cutoffs)
        best_mae = float(np.mean(np.abs(y_true - self.predict(cont_scores))))

        # Multi-start Nelder-Mead around standard midpoints and quantile-informed points
        starts = [
            [1.5, 2.5, 3.5, 4.5],
            [1.45, 2.35, 3.35, 4.45],
            [1.6, 2.6, 3.55, 4.5],
        ]
        for start in starts:
            def loss_fn(th):
                th_s = sorted(th)
                preds = np.clip(np.digitize(cont_scores, th_s) + 1, 1, 5)
                mae = float(np.mean(np.abs(y_true - preds)))
                # Tie-breaker favors exact accuracy
                acc = float(np.mean(y_true == preds))
                return mae - 1e-4 * acc

            res = minimize(loss_fn, start, method="Nelder-Mead", options={"maxiter": 400})
            cand = sorted(res.x.tolist())
            preds = np.clip(np.digitize(cont_scores, cand) + 1, 1, 5)
            mae = float(np.mean(np.abs(y_true - preds)))
            if mae < best_mae - 1e-6:
                best_mae = mae
                best_cutoffs = cand

        self.cutoffs = best_cutoffs
        return self

    def predict(self, cont_scores: np.ndarray) -> np.ndarray:
        return np.clip(np.digitize(cont_scores, self.cutoffs) + 1, 1, 5).astype(int)
