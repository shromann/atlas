"""Tests for hypothesis schemas and the experimentation engine."""

import os
import tempfile
from datetime import UTC, datetime, timedelta

import pytest

from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine, ExperimentConfig
from atlas.experiments.schemas import ExperimentConclusion
from atlas.hypotheses.schemas import ExpectedRelationship, Hypothesis, HypothesisStatus


@pytest.fixture
def store():
    d = tempfile.mkdtemp()
    return ResearchStore(os.path.join(d, "test.duckdb"))


def test_hypothesis_is_falsifiable():
    h = Hypothesis(
        title="t", description="d", economic_rationale="r", mechanism="m",
        instruments=["AAPL"], data_sources=["news"],
        independent_variables=["sentiment"], dependent_variables=["ret"],
        prediction_horizon="1d", required_data="rd",
        proposed_statistical_test="lagged regression",
        null_hypothesis="no relationship", alternative_hypothesis="relationship",
        success_criteria="significant",
    )
    assert h.is_falsifiable() is True

    h2 = Hypothesis(
        title="t", description="d", economic_rationale="r", mechanism="m",
        instruments=[], data_sources=[], independent_variables=[], dependent_variables=[],
        prediction_horizon="1d", required_data="rd",
        proposed_statistical_test="", null_hypothesis="",
        alternative_hypothesis="", success_criteria="",
    )
    assert h2.is_falsifiable() is False


def test_hypothesis_status_transition():
    h = Hypothesis(
        title="t", description="d", economic_rationale="r", mechanism="m",
        instruments=["AAPL"], data_sources=["synthetic"],
        independent_variables=["x"], dependent_variables=["y"],
        prediction_horizon="1d", required_data="rd",
        proposed_statistical_test="reg", null_hypothesis="h0",
        alternative_hypothesis="h1", success_criteria="sc",
    )
    assert h.status == HypothesisStatus.PROPOSED
    h.mark(HypothesisStatus.SUPPORTED)
    assert h.status == HypothesisStatus.SUPPORTED
    assert h.version == 2


def test_expected_relationship_enum():
    assert ExpectedRelationship.POSITIVE.value == "positive"
    assert ExpectedRelationship.NEGATIVE.value == "negative"


def test_experiment_conclusion_values():
    assert ExperimentConclusion.SUPPORTED.value == "supported"
    assert ExperimentConclusion.REJECTED.value == "rejected"


def test_experiment_engine_rejects_non_falsifiable(store):
    h = Hypothesis(
        title="t", description="d", economic_rationale="r", mechanism="m",
        instruments=[], data_sources=[], independent_variables=[], dependent_variables=[],
        prediction_horizon="1d", required_data="rd",
        proposed_statistical_test="", null_hypothesis="", alternative_hypothesis="",
        success_criteria="",
    )
    eng = ExperimentationEngine(store)
    cfg = ExperimentConfig(
        hypothesis_id=str(h.hypothesis_id), symbol="AAPL",
        start=datetime(2026, 1, 1, tzinfo=UTC),
        end=datetime(2026, 6, 1, tzinfo=UTC),
        train_end=datetime(2026, 3, 1, tzinfo=UTC),
        test_start=datetime(2026, 4, 1, tzinfo=UTC),
    )
    with pytest.raises(Exception):
        eng.run(h, cfg)


def test_experiment_supported_on_planted_signal(store):
    from atlas.data.ingestion import Ingestor
    from atlas.data.providers.synthetic import make_synthetic_provider

    prov = make_synthetic_provider(seed=42)
    prov.initialize()
    end = datetime(2026, 6, 1, tzinfo=UTC)
    start = datetime(2025, 12, 1, tzinfo=UTC)
    ing = Ingestor(store)
    ing.ingest_symbols(prov, ["AAPL"], start, end)

    h = Hypothesis(
        title="sentiment leads return", description="d", economic_rationale="r",
        mechanism="m", instruments=["AAPL"], data_sources=["synthetic"],
        independent_variables=["news_sentiment"], dependent_variables=["next_day_return"],
        expected_relationship="negative", prediction_horizon="1d",
        required_data="rd", proposed_statistical_test="lagged regression",
        null_hypothesis="h0", alternative_hypothesis="h1", success_criteria="sc",
    )
    from atlas.knowledge.store import KnowledgeStore
    KnowledgeStore(store).save_hypothesis(h)
    eng = ExperimentationEngine(store)
    cfg = ExperimentConfig(
        hypothesis_id=str(h.hypothesis_id), symbol="AAPL",
        start=start, end=end,
        train_end=start + timedelta(days=80),
        test_start=start + timedelta(days=100),
        embargo_days=5,
    )
    outcome = eng.run(h, cfg)
    assert outcome.conclusion in (
        ExperimentConclusion.SUPPORTED, ExperimentConclusion.PARTIALLY_SUPPORTED
    )
    assert outcome.experiment_id is not None
