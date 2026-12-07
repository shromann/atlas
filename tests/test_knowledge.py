"""Tests for the knowledge base, semantic retrieval, and reporting."""

import os
import tempfile

import pytest

from atlas.data.storage import ResearchStore
from atlas.experiments.schemas import ExperimentConclusion
from atlas.hypotheses.schemas import Hypothesis
from atlas.knowledge.store import KnowledgeStore
from atlas.reporting.report import ResearchReport


@pytest.fixture
def store():
    d = tempfile.mkdtemp()
    return ResearchStore(os.path.join(d, "kb.duckdb"))


def _mk_hypothesis(store, title, instruments=("AAPL",)):
    h = Hypothesis(
        title=title,
        description=f"description for {title}",
        economic_rationale="rationale",
        mechanism="mechanism",
        instruments=list(instruments),
        data_sources=["news"],
        independent_variables=["sentiment"],
        dependent_variables=["ret"],
        expected_relationship="negative",
        prediction_horizon="1d",
        required_data="data",
        proposed_statistical_test="lagged regression",
        null_hypothesis="h0",
        alternative_hypothesis="h1",
        success_criteria="sc",
    )
    KnowledgeStore(store).save_hypothesis(h)
    return h


def test_knowledge_save_and_list(store):
    _mk_hypothesis(store, "news sentiment and AAPL returns")
    _mk_hypothesis(store, "oil prices and CAD forex", instruments=("CAD",))
    df = store.list_hypotheses()
    assert len(df) == 2


def test_semantic_similarity_retrieval(store):
    _mk_hypothesis(store, "negative news sentiment predicts AAPL downside")
    _mk_hypothesis(store, "oil inventory predicts crude price")
    ks = KnowledgeStore(store)
    results = ks.similar_hypotheses("news sentiment predicts equity downside", top_k=3)
    assert len(results) >= 1
    assert results[0]["similarity"] > 0.1


def test_report_summary(store):
    h = _mk_hypothesis(store, "hypothesis one")
    eid = store.insert_experiment({
        "hypothesis_id": h.hypothesis_id, "dataset_version": "1",
        "feature_configuration": {},
        "training_period": {"start": "2026-01-01", "end": "2026-02-01"},
        "test_period": {"start": "2026-02-01", "end": "2026-03-01"},
        "statistical_methodology": "reg",
        "conclusion": ExperimentConclusion.SUPPORTED.value,
        "p_value": 0.01,
        "adjusted_significance": 0.02,
        "sample_size": 100,
    })
    store.insert_result(eid, "sharpe", 1.5)

    reporter = ResearchReport(store)
    rep = reporter.generate()
    assert rep["total_hypotheses"] == 1
    assert rep["total_experiments"] == 1
    assert rep["statistically_significant"] == 1
    assert rep["supported"] == 1
    md = reporter.to_markdown(rep)
    assert "# Atlas Research Report" in md
