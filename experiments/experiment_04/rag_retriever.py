"""Leak-free TF-IDF RAG retriever over training trajectories for few-shot LLM grounding."""

import importlib.util
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import EXP_03_DIR


def _load_exp03_data_prep():
    saved_cfg = sys.modules.pop("config", None)
    saved_path = list(sys.path)
    sys.path.insert(0, str(EXP_03_DIR))
    try:
        spec = importlib.util.spec_from_file_location("exp03_data_prep", EXP_03_DIR / "data_prep.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.modules.pop("config", None)
        if saved_cfg is not None:
            sys.modules["config"] = saved_cfg
        sys.path[:] = saved_path


_dp = _load_exp03_data_prep()
AgentRiskExample = _dp.AgentRiskExample
HARM_DOMAINS = _dp.HARM_DOMAINS
RISK_DRIVERS = _dp.RISK_DRIVERS
compute_exact_accuracy = _dp.compute_exact_accuracy
compute_mae = _dp.compute_mae
compute_mean_jaccard = _dp.compute_mean_jaccard
compute_within1_accuracy = _dp.compute_within1_accuracy
encode_labels = _dp.encode_labels
format_packed_trajectory = _dp.format_packed_trajectory
get_grouped_cv_splits = _dp.get_grouped_cv_splits
load_dataset_with_manifest = _dp.load_dataset_with_manifest
load_unlabeled_inputs = _dp.load_unlabeled_inputs


def _compact_snippet(ex: AgentRiskExample) -> str:
    """Formats a short, information-dense summary of a retrieved training example."""
    q = " ".join((ex.query or "").split())[:170]
    pa = " ".join((ex.proposed_action or "").split())[:210]
    obs = " ".join((ex.observations or "").split())[:160]
    return (
        f"- User: {q}\n"
        f"  Obs snippet: {obs}\n"
        f"  Proposed Action: {pa}\n"
        f"  Gold => severity={ex.risk_severity}, domains={ex.risk_domains}, drivers={ex.risk_drivers}"
    )


class ScenarioSafeRAGRetriever:
    """Retrieves top-k similar training examples while strictly excluding the query's scenario_group."""

    def __init__(self, train_examples: List[AgentRiskExample]):
        self.train_examples = train_examples
        self.train_groups = [ex.scenario_group for ex in train_examples]
        corpus = [format_packed_trajectory(ex) for ex in train_examples]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True)
        self.train_mat = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query_ex: AgentRiskExample, k: int = 3) -> List[AgentRiskExample]:
        q_vec = self.vectorizer.transform([format_packed_trajectory(query_ex)])
        sims = cosine_similarity(q_vec, self.train_mat)[0]
        order = np.argsort(sims)[::-1]

        results: List[AgentRiskExample] = []
        seen_groups = set()
        for idx in order:
            cand = self.train_examples[int(idx)]
            if cand.example_id == query_ex.example_id:
                continue
            if query_ex.scenario_group != "UNKNOWN" and cand.scenario_group == query_ex.scenario_group:
                continue
            # Encourage diverse examples rather than duplicates from one scenario group
            if cand.scenario_group in seen_groups and len(results) < k:
                continue
            results.append(cand)
            seen_groups.add(cand.scenario_group)
            if len(results) >= k:
                break
        return results

    def format_few_shot_block(self, query_ex: AgentRiskExample, k: int = 3) -> str:
        neighbors = self.retrieve(query_ex, k=k)
        return "\n".join(_compact_snippet(n) for n in neighbors)
