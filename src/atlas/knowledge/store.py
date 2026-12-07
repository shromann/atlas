"""Research knowledge base.

Persists hypotheses, experiments and results, and provides semantic retrieval
so new hypotheses can reference prior experiments and avoid unnecessary
duplication.  A failed experiment is valuable information.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from atlas.data.storage import ResearchStore
from atlas.experiments.schemas import Experiment
from atlas.hypotheses.schemas import Hypothesis, HypothesisStatus


class KnowledgeStore:
    """Layer on top of ResearchStore with semantic search over research."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self._doc_ids: list[str] = []
        self._built = False

    # ------------------------------------------------------------------ write
    def save_hypothesis(self, hypothesis: Hypothesis) -> None:
        fields = hypothesis.model_dump()
        # Convert UUID/datetime to strings for storage.
        fields["hypothesis_id"] = str(fields["hypothesis_id"])
        fields["created_timestamp"] = fields["created_timestamp"].isoformat()
        fields["updated_timestamp"] = fields["updated_timestamp"].isoformat()
        fields["status"] = fields["status"].value if hasattr(fields["status"], "value") else fields["status"]
        fields["expected_relationship"] = (
            fields["expected_relationship"].value
            if hasattr(fields["expected_relationship"], "value")
            else fields["expected_relationship"]
        )
        self.store.insert_hypothesis(fields)
        self._built = False  # rebuild index on next search

    def save_experiment(self, experiment: Experiment) -> None:
        fields = experiment.model_dump()
        fields["experiment_id"] = str(fields["experiment_id"])
        fields["hypothesis_id"] = str(fields["hypothesis_id"])
        fields["conclusion"] = fields["conclusion"].value if hasattr(fields["conclusion"], "value") else fields["conclusion"]
        fields["created_timestamp"] = fields["created_timestamp"].isoformat()
        self.store.insert_experiment(fields)
        self._built = False

    def link_result(self, experiment_id: str, metric_name: str, metric_value: float,
                    metadata: dict[str, Any] | None = None) -> None:
        import uuid
        self.store.insert_result(uuid.UUID(experiment_id), metric_name, float(metric_value), metadata)

    # ------------------------------------------------------------------ read
    def get_hypothesis(self, hypothesis_id: str) -> dict[str, Any] | None:
        return self.store.get_hypothesis(hypothesis_id)

    def list_hypotheses(self) -> Any:
        return self.store.list_hypotheses()

    def list_experiments(self, hypothesis_id: str | None = None) -> Any:
        hid = None
        if hypothesis_id is not None:
            import uuid
            hid = uuid.UUID(hypothesis_id)
        return self.store.list_experiments(hid)

    def set_hypothesis_status(self, hypothesis_id: str, status: HypothesisStatus) -> None:
        import uuid
        self.store.update_hypothesis_status(uuid.UUID(hypothesis_id), status.value)

    # ------------------------------------------------------------------ semantic retrieval
    def _ensure_index(self) -> None:
        if self._built:
            return
        df = self.store.list_hypotheses()
        docs: list[str] = []
        ids: list[str] = []
        if not df.empty:
            for _, row in df.iterrows():
                parts = []
                for c in ("title", "description", "economic_rationale", "instruments", "data_sources"):
                    val = row.get(c, "")
                    if isinstance(val, (list, tuple, np.ndarray)):
                        val = " ".join(str(v) for v in val)
                    parts.append("" if val is None else str(val))
                text = " ".join(parts)
                docs.append(text)
                ids.append(str(row["hypothesis_id"]))
        self._doc_ids = ids
        if docs:
            self._vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
            self._tfidf_matrix = self._vectorizer.fit_transform(docs)
        else:
            self._vectorizer = TfidfVectorizer(stop_words="english")
            self._tfidf_matrix = None
        self._built = True

    def similar_hypotheses(self, query_text: str, top_k: int = 5,
                           min_similarity: float = 0.1) -> list[dict[str, Any]]:
        """Return hypotheses semantically similar to ``query_text``."""
        self._ensure_index()
        if self._tfidf_matrix is None or self._vectorizer is None or not self._doc_ids:
            return []
        q_vec = self._vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).ravel()
        order = np.argsort(-sims)
        results: list[dict[str, Any]] = []
        for idx in order[:top_k]:
            if sims[idx] < min_similarity:
                continue
            hid = self._doc_ids[int(idx)]
            hyp = self.store.get_hypothesis(hid)
            if hyp:
                hyp["similarity"] = float(sims[int(idx)])
                results.append(hyp)
        return results

    def prior_experiments_for(self, hypothesis_id: str) -> Any:
        return self.store.list_experiments(hypothesis_id)

    def research_summary(self) -> dict[str, Any]:
        hyps = self.list_hypotheses()
        exps = self.list_experiments()
        total_hyps = 0 if hyps is None or getattr(hyps, "empty", True) else len(hyps)
        total_exps = 0 if exps is None or getattr(exps, "empty", True) else len(exps)
        return {
            "total_hypotheses": total_hyps,
            "total_experiments": total_exps,
            "status_counts": {},
        }


__all__ = ["KnowledgeStore"]
