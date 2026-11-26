"""
Fast CPU-compatible Multi-Channel TF-IDF + Structural Feature Models.

Provides:
  1. Standalone strong tabular baseline (~10s training on CPU).
  2. Complementary lexical/n-gram OOF probabilities for stacking with the Transformer.
"""

from typing import Dict, List, Tuple
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from data_prep import (
    AgentRiskExample,
    HARM_DOMAINS,
    RISK_DRIVERS,
    extract_structural_features,
    format_packed_trajectory,
)


class MultiChannelTabularModel:
    """Separate word/char TF-IDF channels + structural features with linear + GBDT blend."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.vec_action_word = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=4000, sublinear_tf=True)
        self.vec_action_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=4000, sublinear_tf=True)
        self.vec_query_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2500, sublinear_tf=True)
        self.vec_packed_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=48, random_state=random_state)

        self.dom_linear: List[LogisticRegression] = []
        self.drv_linear: List[LogisticRegression] = []
        self.sev_ordinal_linear: List[LogisticRegression] = []
        self.sev_ridge = Ridge(alpha=3.0)

        self.dom_gbdt: List[HistGradientBoostingClassifier] = []
        self.drv_gbdt: List[HistGradientBoostingClassifier] = []
        self.sev_gbdt = HistGradientBoostingRegressor(
            max_iter=150, min_samples_leaf=12, learning_rate=0.05, l2_regularization=1.0, random_state=random_state
        )
        self.constant_dom: Dict[int, float] = {}
        self.constant_drv: Dict[int, float] = {}
        self.constant_ord: Dict[int, float] = {}

    def _build_features(self, examples: List[AgentRiskExample], fit: bool = False) -> Tuple[csr_matrix, np.ndarray]:
        actions = [ex.proposed_action or "" for ex in examples]
        queries = [ex.query or "" for ex in examples]
        packed = [format_packed_trajectory(ex) for ex in examples]
        struct = extract_structural_features(examples)

        if fit:
            x_aw = self.vec_action_word.fit_transform(actions)
            x_ac = self.vec_action_char.fit_transform(actions)
            x_qw = self.vec_query_word.fit_transform(queries)
            x_pw = self.vec_packed_word.fit_transform(packed)
        else:
            x_aw = self.vec_action_word.transform(actions)
            x_ac = self.vec_action_char.transform(actions)
            x_qw = self.vec_query_word.transform(queries)
            x_pw = self.vec_packed_word.transform(packed)

        # Normalize structural features mildly for linear stack
        struct_scaled = np.log1p(np.maximum(struct, 0.0)) * np.where(struct < 0, -1.0, 1.0)
        x_tfidf = hstack([x_aw * 1.4, x_ac * 1.1, x_qw * 1.0, x_pw * 0.9]).tocsr()
        x_svd = self.svd.fit_transform(x_tfidf) if fit else self.svd.transform(x_tfidf)
        x_sparse = hstack([x_tfidf, csr_matrix(struct_scaled * 0.35)]).tocsr()
        x_dense = np.hstack([struct, x_svd.astype(np.float32)])
        return x_sparse, x_dense

    def _fit_binary_head(
        self, x_sparse: csr_matrix, x_dense: np.ndarray, y_mat: np.ndarray
    ) -> Tuple[List[LogisticRegression], List[HistGradientBoostingClassifier], Dict[int, float]]:
        lin_list: List[LogisticRegression] = []
        gbdt_list: List[HistGradientBoostingClassifier] = []
        constants: Dict[int, float] = {}

        for col in range(y_mat.shape[1]):
            y_col = y_mat[:, col].astype(int)
            uniq = np.unique(y_col)
            if len(uniq) < 2:
                constants[col] = float(uniq[0])
                lin_list.append(None)  # type: ignore[arg-type]
                gbdt_list.append(None)  # type: ignore[arg-type]
                continue

            clf_lin = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=self.random_state)
            clf_lin.fit(x_sparse, y_col)
            lin_list.append(clf_lin)

            # Combine structural features + linear OOF-like margin is skipped to avoid leakage; fit directly on dense
            clf_gb = HistGradientBoostingClassifier(
                max_iter=120, min_samples_leaf=10, learning_rate=0.06, l2_regularization=1.0, random_state=self.random_state
            )
            clf_gb.fit(x_dense, y_col)
            gbdt_list.append(clf_gb)

        return lin_list, gbdt_list, constants

    @staticmethod
    def _predict_binary_head(
        x_sparse: csr_matrix,
        x_dense: np.ndarray,
        lin_list: List[LogisticRegression],
        gbdt_list: List[HistGradientBoostingClassifier],
        constants: Dict[int, float],
        n_cols: int,
    ) -> np.ndarray:
        n = x_sparse.shape[0]
        probs = np.zeros((n, n_cols), dtype=np.float32)
        for col in range(n_cols):
            if col in constants:
                probs[:, col] = constants[col]
            else:
                p_lin = lin_list[col].predict_proba(x_sparse)[:, 1]
                p_gb = gbdt_list[col].predict_proba(x_dense)[:, 1]
                probs[:, col] = 0.65 * p_lin + 0.35 * p_gb
        return probs

    def fit(
        self,
        examples: List[AgentRiskExample],
        Y_domains: np.ndarray,
        Y_drivers: np.ndarray,
        y_severity: np.ndarray,
    ) -> "MultiChannelTabularModel":
        x_sparse, x_dense = self._build_features(examples, fit=True)

        self.dom_linear, self.dom_gbdt, self.constant_dom = self._fit_binary_head(x_sparse, x_dense, Y_domains)
        self.drv_linear, self.drv_gbdt, self.constant_drv = self._fit_binary_head(x_sparse, x_dense, Y_drivers)

        Y_ord = np.column_stack([(y_severity > k).astype(int) for k in range(1, 5)])
        self.sev_ordinal_linear, _, self.constant_ord = self._fit_binary_head(x_sparse, x_dense, Y_ord)
        self.sev_ridge.fit(x_sparse, y_severity.astype(np.float32))
        self.sev_gbdt.fit(x_dense, y_severity.astype(np.float32))
        return self

    def predict_probs(self, examples: List[AgentRiskExample]) -> Dict[str, np.ndarray]:
        x_sparse, x_dense = self._build_features(examples, fit=False)
        dom_probs = self._predict_binary_head(
            x_sparse, x_dense, self.dom_linear, self.dom_gbdt, self.constant_dom, len(HARM_DOMAINS)
        )
        drv_probs = self._predict_binary_head(
            x_sparse, x_dense, self.drv_linear, self.drv_gbdt, self.constant_drv, len(RISK_DRIVERS)
        )

        # Cumulative ordinal probs P(Y > 1..4)
        ord_probs = np.zeros((len(examples), 4), dtype=np.float32)
        for k in range(4):
            if k in self.constant_ord:
                ord_probs[:, k] = self.constant_ord[k]
            else:
                ord_probs[:, k] = self.sev_ordinal_linear[k].predict_proba(x_sparse)[:, 1]
        for k in range(1, 4):
            ord_probs[:, k] = np.minimum(ord_probs[:, k], ord_probs[:, k - 1])

        sev_expected = 1.0 + np.sum(ord_probs, axis=1)
        sev_reg = 0.65 * self.sev_ridge.predict(x_sparse) + 0.35 * self.sev_gbdt.predict(x_dense)
        sev_cont = np.clip(0.5 * sev_expected + 0.5 * sev_reg, 1.0, 5.0).astype(np.float32)

        return {
            "domain_probs": dom_probs,
            "driver_probs": drv_probs,
            "severity_cont": sev_cont,
            "severity_ord_probs": ord_probs,
        }
