"""Tests for Phase 7: Real-World Alpha Discovery and Validation."""

import os
import tempfile
import uuid
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from atlas.agents.evolution import HypothesisEvolutionAgent, ResearchBudget
from atlas.cross_source.discovery import (
    CrossSourceDiscovery,
    DiscoveredRelationship,
)
from atlas.data.storage import ResearchStore
from atlas.data.validation import DataValidator, validate_all_providers
from atlas.hypotheses.schemas import Hypothesis
from atlas.knowledge.leaderboard import AlphaLeaderboard, LeaderboardEntry
from atlas.regimes.detection import RegimeDetector, classify_regimes
from atlas.reporting.discovery_report import DiscoveryReport
from atlas.statistics.advanced import (
    bootstrap_stability,
    conditional_performance,
    deflated_sharpe_ratio,
    probability_calibration,
    probability_of_backtest_overfitting,
    purged_embargoed_cv,
)
from atlas.temporal.alignment import TemporalRecord, enforce_no_lookahead

# ------------------------------------------------------------------ advanced statistics

def test_deflated_sharpe_single_trial():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.01, 252)
    result = deflated_sharpe_ratio(returns, n_trials=1)
    assert result.n_trials == 1
    assert np.isfinite(result.sharpe)
    assert np.isfinite(result.deflated_sharpe)


def test_deflated_sharpe_many_trials_penalises():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.001, 0.01, 252)
    single = deflated_sharpe_ratio(returns, n_trials=1)
    many = deflated_sharpe_ratio(returns, n_trials=1000)
    assert many.deflated_sharpe <= single.deflated_sharpe + 1e-6


def test_pbo_overfitting():
    srs = [0.5] * 10 + [2.0]
    result = probability_of_backtest_overfitting(srs, threshold=1.0)
    assert 0.0 <= result.pbo <= 1.0
    assert result.n_backtests == 11
    assert result.passing_backtests == 1


def test_purged_cv():
    rng = np.random.default_rng(1)
    n = 200
    X = rng.normal(size=n)
    y = 0.3 * X + rng.normal(scale=0.5, size=n)

    def score_fn(Xtr, ytr, Xte, yte):
        from scipy import stats
        return float(stats.pearsonr(Xte, yte)[0])

    result = purged_embargoed_cv(X, y, score_fn, n_folds=5, embargo_days=5, purge_days=2)
    assert result.n_folds > 0
    assert np.isfinite(result.mean_score)


def test_bootstrap_stability():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=5.0, scale=1.0, size=100)
    result = bootstrap_stability(data, np.mean, seed=7)
    assert np.isfinite(result.point_estimate)
    assert np.isfinite(result.ci_lower)
    assert np.isfinite(result.ci_upper)
    assert result.ci_lower < result.point_estimate < result.ci_upper


def test_probability_calibration():
    rng = np.random.default_rng(3)
    n = 200
    probs = rng.uniform(0, 1, n)
    outcomes = (rng.random(n) < probs).astype(float)
    result = probability_calibration(probs, outcomes)
    assert np.isfinite(result.brier_score)
    assert len(result.reliability_bins) <= 10


def test_conditional_performance():
    rng = np.random.default_rng(11)
    n = 200
    returns = rng.normal(0.001, 0.01, n)
    signal = rng.normal(0, 1, n)
    regimes = pd.Series(["bull"] * 100 + ["bear"] * 100)
    results = conditional_performance(returns, signal, regimes)
    assert len(results) == 2
    for r in results:
        assert np.isfinite(r.sharpe)
        assert 0 <= r.win_rate <= 1


# ------------------------------------------------------------------ regimes

def test_regime_detector_trend():
    detector = RegimeDetector()
    prices = pd.Series(
        100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0.001, 0.01, 100))),
        index=pd.date_range("2026-01-01", periods=100, freq="D"),
    )
    results = detector.detect_trend_regime(prices, window=20)
    assert len(results) > 0
    labels = {r.regime_label for r in results}
    assert labels.issubset({"bull", "bear", "neutral"})


def test_regime_detector_volatility():
    detector = RegimeDetector()
    rng = np.random.default_rng(2)
    returns = pd.Series(
        rng.normal(0, 0.02, 100),
        index=pd.date_range("2026-01-01", periods=100, freq="D"),
    )
    results = detector.detect_volatility_regime(returns, window=10)
    labels = {r.regime_label for r in results}
    assert labels.issubset({"high_vol", "low_vol", "normal_vol"})


def test_classify_regimes():
    prices = pd.Series(
        100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0005, 0.01, 100))),
        index=pd.date_range("2026-01-01", periods=100, freq="D"),
        name="AAPL",
    )
    volume = pd.Series(
        np.random.default_rng(3).lognormal(10, 0.5, 100),
        index=prices.index,
    )
    results = classify_regimes(prices, volume)
    assert "trend" in results
    assert "volatility" in results
    assert "memory" in results
    assert "liquidity" in results
    for regs in results.values():
        for r in regs:
            assert r.symbol == "AAPL"


# ------------------------------------------------------------------ temporal alignment

def test_temporal_record_properties():
    rec = TemporalRecord(
        record_id="r1",
        source="synthetic",
        original_source_id="s1",
        event_timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
        publication_timestamp=datetime(2026, 1, 1, 11, 0, tzinfo=UTC),
        first_available_timestamp=datetime(2026, 1, 1, 11, 5, tzinfo=UTC),
        ingestion_timestamp=datetime(2026, 1, 1, 11, 10, tzinfo=UTC),
        prediction_timestamp=datetime(2026, 1, 2, 0, 0, tzinfo=UTC),
    )
    assert rec.publication_lag_seconds == 3600.0
    assert rec.decision_lag_seconds is not None
    assert rec.decision_lag_seconds > 0
    assert rec.is_available_at_prediction() is True

    rec2 = TemporalRecord(
        record_id="r2", source="s", original_source_id="s2",
        event_timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
        publication_timestamp=datetime(2026, 1, 2, 10, 0, tzinfo=UTC),
        ingestion_timestamp=datetime(2026, 1, 2, 11, 0, tzinfo=UTC),
        prediction_timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
    )
    assert rec2.is_available_at_prediction() is False


def test_enforce_no_lookahead():
    df = pd.DataFrame({
        "prediction_timestamp": [
            datetime(2026, 1, 2, tzinfo=UTC),
            datetime(2026, 1, 2, tzinfo=UTC),
        ],
        "publication_timestamp": [
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 3, tzinfo=UTC),
        ],
        "value": [1.0, 2.0],
    })
    filtered = enforce_no_lookahead(df)
    assert len(filtered) == 1
    assert filtered.iloc[0]["value"] == 1.0


# ------------------------------------------------------------------ cross-source discovery

def test_cross_source_discovery_structure(store):
    from atlas.data.ingestion import Ingestor
    from atlas.data.providers.base import Query
    from atlas.data.providers.synthetic import make_synthetic_provider

    prov = make_synthetic_provider(seed=42)
    prov.initialize()
    end = datetime(2026, 6, 1, tzinfo=UTC)
    start = datetime(2025, 12, 1, tzinfo=UTC)
    ing = Ingestor(store)
    ing.ingest_symbols(prov, ["AAPL"], start, end)
    news = prov.retrieve(Query(start=start, end=end))
    store.insert_records(news)

    discovery = CrossSourceDiscovery(store)
    relationships = discovery.discover(["AAPL"], start, end)
    for rel in relationships:
        assert isinstance(rel, DiscoveredRelationship)
        assert rel.independent_source
        assert rel.dependent_source
        assert rel.prediction_horizon
        assert np.isfinite(rel.ic_test)
        assert 0 <= rel.p_value <= 1


# ------------------------------------------------------------------ leaderboard

def _make_hyp(store, title="Test hypothesis"):
    from atlas.knowledge.store import KnowledgeStore
    hid = uuid.uuid4()
    hyp = Hypothesis(
        hypothesis_id=hid,
        title=title,
        description="Test description",
        economic_rationale="Test rationale",
        mechanism="Test mechanism",
        instruments=["AAPL"],
        data_sources=["news"],
        independent_variables=["sentiment"],
        dependent_variables=["return"],
        expected_relationship="negative",
        prediction_horizon="1d",
        required_data="news and price",
        proposed_statistical_test="lagged regression",
        null_hypothesis="no relationship",
        alternative_hypothesis="relationship",
        success_criteria="significant",
        known_limitations="Test limitations.",
    )
    KnowledgeStore(store).save_hypothesis(hyp)
    return str(hid)


def test_leaderboard_add_and_list(store):
    lb = AlphaLeaderboard(store)
    hid = _make_hyp(store)
    eid = lb.add_entry(
        hypothesis_id=hid,
        title="Test hypothesis",
        instruments=["AAPL"],
        data_sources=["news"],
        prediction_horizon="1d",
        sample_size=100,
        effect_size=0.5,
        adjusted_significance=0.01,
        oos_information_coefficient=0.08,
        replication_status="pending",
    )
    assert eid is not None

    entries = lb.list_entries()
    assert len(entries) == 1
    assert entries[0].title == "Test hypothesis"
    assert entries[0].is_promising is True
    assert entries[0].is_replicated is False

    lb.update_replication(eid, "replicated")
    entries = lb.list_entries(replicated_only=True)
    assert len(entries) == 1

    summary = lb.summary()
    assert summary["total_entries"] == 1
    assert summary["promising"] == 1
    assert summary["replicated"] == 1


def test_leaderboard_entry_properties():
    entry = LeaderboardEntry(
        entry_id="e1", hypothesis_id="h1", title="t",
        instruments=["AAPL"], data_sources=["news"],
        prediction_horizon="1d", sample_size=100,
        effect_size=0.5, adjusted_significance=0.01,
        oos_information_coefficient=0.08,
        replication_status="pending",
        discovery_timestamp=datetime.now(UTC),
    )
    assert entry.is_promising is True

    entry2 = LeaderboardEntry(
        entry_id="e2", hypothesis_id="h2", title="t2",
        instruments=["AAPL"], data_sources=["news"],
        prediction_horizon="1d", sample_size=100,
        adjusted_significance=0.5,
        oos_information_coefficient=0.01,
        replication_status="pending",
        discovery_timestamp=datetime.now(UTC),
    )
    assert entry2.is_promising is False


# ------------------------------------------------------------------ discovery report

def test_discovery_report(store):
    lb = AlphaLeaderboard(store)
    hid = _make_hyp(store, "News sentiment predicts AAPL returns")
    eid = lb.add_entry(
        hypothesis_id=hid,
        title="News sentiment predicts AAPL returns",
        instruments=["AAPL"],
        data_sources=["news", "synthetic"],
        prediction_horizon="1d",
        sample_size=100,
        adjusted_significance=0.01,
        oos_information_coefficient=0.08,
        replication_status="pending",
    )

    reporter = DiscoveryReport(store)
    report = reporter.generate(hypothesis_id=hid)
    assert report["entry"]["title"] == "News sentiment predicts AAPL returns"
    assert report["entry"]["is_promising"] is True
    assert report["what_was_discovered"]
    assert report["why_it_might_exist"]
    assert report["known_limitations"]
    assert report["recommended_follow_up"]
    assert len(report["important_caveats"]) > 0

    md = reporter.to_markdown(report)
    assert "# Discovery Report:" in md
    assert "Important Caveats" in md


# ------------------------------------------------------------------ evolution agent

def test_evolution_agent(store):
    from atlas.data.ingestion import Ingestor
    from atlas.data.providers.synthetic import make_synthetic_provider

    prov = make_synthetic_provider(seed=42)
    prov.initialize()
    end = datetime(2026, 6, 1, tzinfo=UTC)
    start = datetime(2025, 12, 1, tzinfo=UTC)
    ing = Ingestor(store)
    ing.ingest_symbols(prov, ["AAPL"], start, end)

    budget = ResearchBudget(max_experiments=5, max_hypotheses=5, max_cycles=3)
    agent = HypothesisEvolutionAgent(store)
    report = agent.evolve("AAPL", days=180, budget=budget)

    assert report["symbol"] == "AAPL"
    assert len(report["cycles"]) > 0
    for cycle in report["cycles"]:
        assert "conclusion" in cycle
        assert "weaknesses" in cycle
        assert "is_validated" in cycle
        assert "follow_up" in cycle


# ------------------------------------------------------------------ data validation

def test_data_validator_structure(store):
    from atlas.data.providers.synthetic import make_synthetic_provider
    prov = make_synthetic_provider(seed=42)
    prov.initialize()

    validator = DataValidator(store)
    report = validator.check_provider_health(prov)
    assert report.provider == "synthetic"
    assert isinstance(report.healthy, bool)
    assert isinstance(report.quality_results, list)
    assert 0.0 <= report.overall_quality <= 1.0


def test_validate_all_providers(store):
    reports = validate_all_providers(store)
    assert isinstance(reports, list)
    for rep in reports:
        assert rep.provider
        assert isinstance(rep.healthy, bool)


@pytest.fixture
def store():
    d = tempfile.mkdtemp()
    return ResearchStore(os.path.join(d, "test.duckdb"))
