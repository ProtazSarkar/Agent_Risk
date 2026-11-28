"""Multi-Channel Lexical + Graph-Provenance Tabular Model for Experiment 08."""

from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold

from config import DOMAINS, DRIVERS


class TabularProvenanceChannel:
    """Word/char TF-IDF across [PROPOSED, USER, PACKED] + 22 node struct + 10 graph_meta."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.vec_pa_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=4500, sublinear_tf=True)
        self.vec_pa_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=4500, sublinear_tf=True)
        self.vec_u_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2500, sublinear_tf=True)
        self.vec_all_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=8000, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components=48, random_state=random_state)

        self.dom_lin: List[LogisticRegression] = []
        self.dom_gb: List[HistGradientBoostingClassifier] = []
        self.drv_lin: List[LogisticRegression] = []
        self.drv_gb: List[HistGradientBoostingClassifier] = []
        self.const_dom: Dict[int, float] = {}
        self.const_drv: Dict[int, float] = {}
        self.sev_ridge = Ridge(alpha=3.0)
        self.sev_gb = HistGradientBoostingRegressor(
            max_iter=150, min_samples_leaf=12, learning_rate=0.05, l2_regularization=1.0, random_state=random_state
        )

    def _featurize(self, graphs: List[dict], fit: bool = False) -> Tuple[csr_matrix, np.ndarray]:
        pa_texts = [g["proposed_text"] for g in graphs]
        u_texts = [g["user_text"] for g in graphs]
        seq_texts = [g["packed_seq"] for g in graphs]
        struct = np.vstack([
            np.concatenate([g["struct_feats"][g["prop_idx"]], g["graph_meta"]]) for g in graphs
        ]).astype(np.float32)

        if fit:
            x_paw = self.vec_pa_w.fit_transform(pa_texts)
            x_pac = self.vec_pa_c.fit_transform(pa_texts)
            x_uw = self.vec_u_w.fit_transform(u_texts)
            x_aw = self.vec_all_w.fit_transform(seq_texts)
        else:
            x_paw = self.vec_pa_w.transform(pa_texts)
            x_pac = self.vec_pa_c.transform(pa_texts)
            x_uw = self.vec_u_w.transform(u_texts)
            x_aw = self.vec_all_w.transform(seq_texts)

        st_scaled = np.log1p(np.maximum(struct, 0.0)) * np.where(struct < 0, -1.0, 1.0)
        x_tfidf = hstack([x_paw * 1.4, x_pac * 1.1, x_uw * 1.0, x_aw * 0.9]).tocsr()
        x_svd = self.svd.fit_transform(x_tfidf) if fit else self.svd.transform(x_tfidf)
        x_sparse = hstack([x_tfidf, csr_matrix(st_scaled * 0.35)]).tocsr()
        x_dense = np.hstack([struct, x_svd.astype(np.float32)])
        return x_sparse, x_dense

    def _fit_head(self, x_sparse: csr_matrix, x_dense: np.ndarray, y_mat: np.ndarray):
        lin_list, gb_list, consts = [], [], {}
        for col in range(y_mat.shape[1]):
            yc = y_mat[:, col].astype(int)
            if yc.sum() == 0 or yc.sum() == len(yc):
                consts[col] = float(yc.mean())
                lin_list.append(None)
                gb_list.append(None)
                continue
            clf_l = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=self.random_state)
            clf_l.fit(x_sparse, yc)
            clf_g = HistGradientBoostingClassifier(
                max_iter=120, min_samples_leaf=10, learning_rate=0.06, l2_regularization=1.0, random_state=self.random_state
            )
            clf_g.fit(x_dense, yc)
            lin_list.append(clf_l)
            gb_list.append(clf_g)
        return lin_list, gb_list, consts

    @staticmethod
    def _pred_head(x_sparse: csr_matrix, x_dense: np.ndarray, lin_list, gb_list, consts, n_cols: int) -> np.ndarray:
        probs = np.zeros((x_dense.shape[0], n_cols), dtype=np.float32)
        for col in range(n_cols):
            if col in consts:
                probs[:, col] = consts[col]
                continue
            p_l = lin_list[col].predict_proba(x_sparse)[:, 1]
            p_g = gb_list[col].predict_proba(x_dense)[:, 1]
            probs[:, col] = 0.65 * p_l + 0.35 * p_g
        return probs

    def fit(self, graphs: List[dict], y_sev: np.ndarray, y_dom: np.ndarray, y_drv: np.ndarray):
        xs, xd = self._featurize(graphs, fit=True)
        self.dom_lin, self.dom_gb, self.const_dom = self._fit_head(xs, xd, y_dom)
        self.drv_lin, self.drv_gb, self.const_drv = self._fit_head(xs, xd, y_drv)
        self.sev_ridge.fit(xs, y_sev.astype(np.float32))
        self.sev_gb.fit(xd, y_sev.astype(np.float32))
        return self

    def predict(self, graphs: List[dict]) -> Dict[str, np.ndarray]:
        xs, xd = self._featurize(graphs, fit=False)
        dom_p = self._pred_head(xs, xd, self.dom_lin, self.dom_gb, self.const_dom, len(DOMAINS))
        drv_p = self._pred_head(xs, xd, self.drv_lin, self.drv_gb, self.const_drv, len(DRIVERS))
        sev_c = 0.65 * self.sev_ridge.predict(xs) + 0.35 * self.sev_gb.predict(xd)
        return {"sev_cont": sev_c.astype(np.float32), "dom_probs": dom_p, "drv_probs": drv_p}


def train_5fold_tabular(
    train_graphs: List[dict],
    dev_graphs: List[dict],
    y_sev: np.ndarray,
    y_dom: np.ndarray,
    y_drv: np.ndarray,
    groups: np.ndarray,
    seed: int = 42,
):
    gkf = GroupKFold(n_splits=5)
    oof_sev = np.zeros(len(train_graphs), dtype=np.float32)
    oof_dom = np.zeros((len(train_graphs), len(DOMAINS)), dtype=np.float32)
    oof_drv = np.zeros((len(train_graphs), len(DRIVERS)), dtype=np.float32)
    dev_s, dev_d, dev_r = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_graphs, groups=groups), start=1):
        mdl = TabularProvenanceChannel(random_state=seed + fold).fit(
            [train_graphs[i] for i in tr_idx], y_sev[tr_idx], y_dom[tr_idx], y_drv[tr_idx]
        )
        va_out = mdl.predict([train_graphs[i] for i in va_idx])
        oof_sev[va_idx] = va_out["sev_cont"]
        oof_dom[va_idx] = va_out["dom_probs"]
        oof_drv[va_idx] = va_out["drv_probs"]

        dv_out = mdl.predict(dev_graphs)
        dev_s.append(dv_out["sev_cont"])
        dev_d.append(dv_out["dom_probs"])
        dev_r.append(dv_out["drv_probs"])

    return oof_sev, oof_dom, oof_drv, np.mean(dev_s, axis=0), np.mean(dev_d, axis=0), np.mean(dev_r, axis=0)
