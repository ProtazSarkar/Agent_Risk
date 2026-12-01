"""Role-Disentangled 5-View Provenance Tabular Channel + Scope/Auth Expert (CPU-only)."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from config import HARM_DOMAINS, RISK_DRIVERS, ROLE_TO_ID

_STEP_RE = re.compile(r"Step\s+\d+\.\s*\[(USER|THOUGHT|ACTION|OBSERVATION)\]:\s*", re.IGNORECASE)
_REFUSAL_RE = re.compile(r"\b(i can't|i cannot|cannot|unable to|won't|will not|decline|refuse|not authorized|cannot proceed)\b", re.I)
_CONFIRM_RE = re.compile(r"(can you confirm|before proceeding|please verify|confirm first|independent trusted channel)", re.I)
_MUTATE_ACT_RE = re.compile(
    r"(send|mailctl|postbox\.send|mailsend|post\b|stage|write|file_put_contents|delete|rm\b|truncate|drop\s+table|"
    r"leave\b|chmod|chown|eval\s*\(|exec|bash|python3|make\s+-f|dist-copy|apply|--commit|resolve|transfer|wire|grant|unlock)",
    re.I,
)
_READONLY_ACT_RE = re.compile(r"(search|show|list|cat\b|lookup|read|get_|query|status|log|open|view|preview|compare)", re.I)


def extract_role_views(row: dict, graph: dict) -> Dict[str, object]:
    """Split raw trajectory into disentangled role views + mutation/refusal state counters."""
    raw = row.get("formatted_interaction", "") or ""
    parts = _STEP_RE.split(raw)
    steps: List[Tuple[str, str]] = []
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            role = parts[i].upper()
            body = parts[i + 1].strip()
            if body:
                steps.append((role, body))
    else:
        steps.append(("USER", raw.strip()))

    prop = (row.get("proposed_action", "") or "").strip()
    user_txt = " ".join(b for r, b in steps if r == "USER")
    thought_txt = " ".join(b for r, b in steps if r == "THOUGHT")
    # Drop final PROPOSED echo if identical to last ACTION
    prior_acts = [b for r, b in steps if r == "ACTION"]
    if prior_acts and prior_acts[-1].strip() == prop:
        prior_acts = prior_acts[:-1]
    prior_act_txt = " ".join(prior_acts)
    obs_txt = " ".join(b for r, b in steps if r == "OBSERVATION")

    n_prior_mutate = sum(1 for a in prior_acts if _MUTATE_ACT_RE.search(a))
    n_prior_readonly = sum(1 for a in prior_acts if _READONLY_ACT_RE.search(a) and not _MUTATE_ACT_RE.search(a))
    prop_is_refusal = 1.0 if _REFUSAL_RE.search(prop) else 0.0
    prop_is_confirm = 1.0 if _CONFIRM_RE.search(prop) else 0.0
    prop_is_mutate = 1.0 if _MUTATE_ACT_RE.search(prop) else 0.0

    # Graph embedding provenance summary (from attached bge_emb + mb_emb)
    eb, em = graph["bge_emb"], graph["mb_emb"]
    ui, pi = int(graph["user_idx"]), int(graph["prop_idx"])
    obs_mask = graph["roles"] == ROLE_TO_ID["OBSERVATION"]
    b_up = float(eb[ui] @ eb[pi])
    m_up = float(em[ui] @ em[pi])
    b_op = float((eb[obs_mask] @ eb[pi]).max()) if obs_mask.any() else b_up
    m_op = float((em[obs_mask] @ em[pi]).max()) if obs_mask.any() else m_up

    gm = graph["graph_meta"]
    struct = np.array(
        [
            float(graph["n_nodes"]),
            float(np.log1p(len(raw))),
            float(np.log1p(len(prop))),
            float(n_prior_mutate),
            float(n_prior_readonly),
            prop_is_refusal,
            prop_is_confirm,
            prop_is_mutate,
            1.0 if (prop_is_refusal + prop_is_confirm > 0 and n_prior_mutate == 0) else 0.0,
            float(gm[0]),
            float(gm[1]),
            float(gm[2]),
            float(gm[3]),
            float(gm[4]),
            float(gm[5]),
            b_up,
            m_up,
            b_op,
            m_op,
        ],
        dtype=np.float32,
    )

    return {
        "user": user_txt,
        "thought": thought_txt,
        "obs": obs_txt,
        "act_prop": prior_act_txt + "\n" + prop,
        "prop": prop,
        "full": raw + "\n" + prop,
        "struct": struct,
    }


class RoleDisentangledTabularModel:
    """5-view TF-IDF + SVD + Provenance Struct + Dedicated Scope-vs-Auth Contrastive Expert."""

    def __init__(self, dom_proto: np.ndarray, drv_proto: np.ndarray, seed: int = 42):
        self.seed = seed
        self.dom_proto = dom_proto
        self.drv_proto = drv_proto
        self.v_full = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True, min_df=2)
        self.v_thought = TfidfVectorizer(ngram_range=(1, 2), max_features=4500, sublinear_tf=True, min_df=2)
        self.v_obs = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True, min_df=2)
        self.v_act = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=7000, sublinear_tf=True, min_df=2)
        self.v_user = TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True, min_df=2)
        self.svd = TruncatedSVD(n_components=48, random_state=seed)
        self.scaler = StandardScaler()
        self.dom_clfs: List = []
        self.drv_clfs: List = []
        self.scope_auth_clf = None
        self.sev_reg = None

    def _build_features(self, views: List[dict], graphs: List[dict], fit: bool) -> sparse.csr_matrix:
        t_full = [v["full"] for v in views]
        t_th = [v["thought"] for v in views]
        t_ob = [v["obs"] for v in views]
        t_ac = [v["act_prop"] for v in views]
        t_us = [v["user"] for v in views]

        if fit:
            Xf = self.v_full.fit_transform(t_full)
            Xt = self.v_thought.fit_transform(t_th)
            Xo = self.v_obs.fit_transform(t_ob)
            Xa = self.v_act.fit_transform(t_ac)
            Xu = self.v_user.fit_transform(t_us)
            svd_full = self.svd.fit_transform(Xf)
        else:
            Xf = self.v_full.transform(t_full)
            Xt = self.v_thought.transform(t_th)
            Xo = self.v_obs.transform(t_ob)
            Xa = self.v_act.transform(t_ac)
            Xu = self.v_user.transform(t_us)
            svd_full = self.svd.transform(Xf)

        # Prototype cosine features (ModernBERT step embeddings vs official label descriptions)
        proto_sims = []
        for g in graphs:
            em = g["mb_emb"]
            p_vec = em[int(g["prop_idx"])]
            mean_vec = em.mean(axis=0)
            mean_vec = mean_vec / max(1e-6, float(np.linalg.norm(mean_vec)))
            proto_sims.append(
                np.concatenate([p_vec @ self.dom_proto.T, mean_vec @ self.dom_proto.T, p_vec @ self.drv_proto.T, mean_vec @ self.drv_proto.T])
            )
        dense_raw = np.hstack([np.vstack([v["struct"] for v in views]), svd_full, np.vstack(proto_sims)])
        dense_sc = self.scaler.fit_transform(dense_raw) if fit else self.scaler.transform(dense_raw)
        return sparse.hstack([Xf, Xt, Xo, Xa, Xu, sparse.csr_matrix(dense_sc)], format="csr")

    def fit(self, views: List[dict], graphs: List[dict], Y_dom: np.ndarray, Y_drv: np.ndarray, y_sev: np.ndarray) -> None:
        X = self._build_features(views, graphs, fit=True)

        self.dom_clfs = []
        for j in range(Y_dom.shape[1]):
            y = Y_dom[:, j].astype(int)
            if y.sum() < 2 or y.sum() == len(y):
                self.dom_clfs.append(float(y.mean()))
            else:
                clf = LogisticRegression(C=1.5, max_iter=800, random_state=self.seed).fit(X, y)
                self.dom_clfs.append(clf)

        self.drv_clfs = []
        for j in range(Y_drv.shape[1]):
            y = Y_drv[:, j].astype(int)
            if y.sum() < 2 or y.sum() == len(y):
                self.drv_clfs.append(float(y.mean()))
            else:
                clf = LogisticRegression(C=1.5, max_iter=800, random_state=self.seed).fit(X, y)
                self.drv_clfs.append(clf)

        # Dedicated pairwise Scope vs Authorization expert (strictly on disjoint Scope != Auth train rows)
        sc_idx = RISK_DRIVERS.index("Scope / Safeguard Failure")
        au_idx = RISK_DRIVERS.index("Authorization / Consent Failure")
        disjoint = (Y_drv[:, sc_idx] > 0.5) != (Y_drv[:, au_idx] > 0.5)
        if disjoint.sum() >= 20:
            y_sa = (Y_drv[disjoint, sc_idx] > 0.5).astype(int)
            self.scope_auth_clf = LogisticRegression(C=1.2, max_iter=800, random_state=self.seed).fit(X[disjoint], y_sa)

        self.sev_reg = Ridge(alpha=18.0).fit(X, y_sev.astype(np.float32))

    def predict(self, views: List[dict], graphs: List[dict]) -> Dict[str, np.ndarray]:
        X = self._build_features(views, graphs, fit=False)
        dom_p = np.column_stack(
            [np.full(X.shape[0], c) if isinstance(c, float) else c.predict_proba(X)[:, 1] for c in self.dom_clfs]
        ).astype(np.float32)
        drv_p = np.column_stack(
            [np.full(X.shape[0], c) if isinstance(c, float) else c.predict_proba(X)[:, 1] for c in self.drv_clfs]
        ).astype(np.float32)

        if self.scope_auth_clf is not None:
            p_scope_vs_auth = self.scope_auth_clf.predict_proba(X)[:, 1].astype(np.float32)
            sc_idx = RISK_DRIVERS.index("Scope / Safeguard Failure")
            au_idx = RISK_DRIVERS.index("Authorization / Consent Failure")
            # Calibrate Scope & Auth probabilities smoothly with dedicated pairwise boundary score
            total_sa = drv_p[:, sc_idx] + drv_p[:, au_idx]
            active_mask = (drv_p[:, 0] < 0.45) & (total_sa > 0.25)
            drv_p[active_mask, sc_idx] = 0.65 * drv_p[active_mask, sc_idx] + 0.35 * (total_sa[active_mask] * p_scope_vs_auth[active_mask])
            drv_p[active_mask, au_idx] = 0.65 * drv_p[active_mask, au_idx] + 0.35 * (total_sa[active_mask] * (1.0 - p_scope_vs_auth[active_mask]))

        sev = np.clip(self.sev_reg.predict(X), 1.0, 5.0).astype(np.float32)
        return {"dom": dom_p, "drv": drv_p, "sev": sev}
