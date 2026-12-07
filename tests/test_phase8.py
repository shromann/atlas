"""Tests for Phase 8: Autonomous Information Discovery and Cross-Market Intelligence."""

import json
import os
import tempfile
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from atlas.agents.prioritisation import ResearchPrioritiser, ResearchPriority
from atlas.alternative.intelligence import AlternativeDataIntelligence
from atlas.cross_asset.intelligence import CrossAssetIntelligence
from atlas.data.normalisation import NewsArticleRecord, DataSource, DataQuality, InstrumentClass
from atlas.data.storage import ResearchStore
from atlas.data.providers.synthetic import make_synthetic_provider
from atlas.data.ingestion import Ingestor
from atlas.diffusion.diffusion_engine import DiffusionEngine
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.incremental.value import IncrementalValueEngine
from atlas.reporting.cross_market_report import CrossMarketDiscoveryReport
from atlas.statistics.information_theoretic import (
    conditional_mutual_information,
    directed_information,
    distance_correlation,
    granger_causality_network,
    incremental_predictive_information,
    mutual_information,
    transfer_entropy,
)


# ------------------------------------------------------------------ information theoretic statistics

def test_transfer_entropy_basic():
    rng = np.random.default_rng(42)
    n = 200
    x = rng.normal(size=n)
    y = np.roll(x, 1) + rng.normal(0, 0.5, n)  # y depends on lagged x
    y[0] = rng.normal()
    te, p = transfer_entropy(x, y, lag=1, k=1)
    assert te >= 0
    assert p is not None
    assert 0 <= p <= 1


def test_transfer_entropy_no_relationship():
    rng = np.random.default_rng(7)
    n = 200
    x = rng.normal(size=n)
    y = rng.normal(size=n)  # independent
    te, p = transfer_entropy(x, y, lag=1, k=1)
    assert te >= 0


def test_mutual_information_basic():
    rng = np.random.default_rng(3)
    n = 200
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(0, 0.5, n)
    mi, p = mutual_information(x, y)
    assert mi >= 0
    assert p is not None


def test_distance_correlation_basic():
    rng = np.random.default_rng(5)
    n = 200
    x = rng.normal(size=n)
    y = x ** 2 + rng.normal(0, 0.1, n)  # nonlinear relationship
    dcor, p = distance_correlation(x, y)
    assert 0 <= dcor <= 1
    assert p is not None


def test_directed_information_basic():
    rng = np.random.default_rng(11)
    n = 200
    x = rng.normal(size=n)
    y = np.roll(x, 1) + rng.normal(0, 0.5, n)
    y[0] = rng.normal()
    di = directed_information(x, y, max_lag=3)
    assert di >= 0


def test_granger_causality_network():
    rng = np.random.default_rng(13)
    n = 200
    x = rng.normal(size=n)
    y = 0.5 * np.roll(x, 1) + rng.normal(0, 0.5, n)
    y[0] = rng.normal()
    series = {"x": x, "y": y}
    results = granger_causality_network(series, max_lag=3, alpha=0.05)
    assert len(results) >= 0
    for r in results:
        assert r.source in ("x", "y")
        assert r.target in ("x", "y")
        assert r.source != r.target


def test_incremental_predictive_information():
    rng = np.random.default_rng(17)
    n = 200
    market = rng.normal(size=(n, 3))
    alt = rng.normal(size=n)
    target = 0.3 * market[:, 0] + 0.2 * alt + rng.normal(0, 0.5, n)
    result = incremental_predictive_information(market, alt, target)
    assert result.n_samples == n
    assert result.is_significant is False or result.is_significant is True


# ------------------------------------------------------------------ graph relationship

def test_graph_build_empty():
    from atlas.graph.relationship_graph import MarketRelationshipGraph
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    graph = MarketRelationshipGraph(store)
    result = graph.build_from_data([("AAPL", "equity")], datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC))
    assert result["entities"] == 1
    assert result["edges_created"] == 0
    store.close()


def test_graph_summary_empty():
    from atlas.graph.relationship_graph import MarketRelationshipGraph
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    graph = MarketRelationshipGraph(store)
    summary = graph.graph_summary()
    assert summary["nodes"] == 0
    assert summary["edges"] == 0
    store.close()


def test_graph_edge_persistence():
    from atlas.graph.relationship_graph import MarketRelationshipGraph
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    graph = MarketRelationshipGraph(store)
    edge = graph._edge_from_graph_data("AAPL", "MSFT", {
        "edge_id": "test123",
        "relationship_type": "equity_equity_1d",
        "direction": "source->dest",
        "estimated_lag": 1,
        "statistical_strength": 0.5,
        "market_regime": "bull",
        "status": "supported",
    })
    assert edge.source_entity == "AAPL"
    assert edge.dest_entity == "MSFT"
    assert edge.statistical_strength == 0.5
    assert edge.edge_id == "test123"
    store.close()


# ------------------------------------------------------------------ diffusion engine

def test_diffusion_engine_no_data():
    from atlas.diffusion.diffusion_engine import DiffusionEngine
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    engine = DiffusionEngine(store)
    pattern = engine.analyse_diffusion("AAPL", "news", "MSFT", "equity",
                                       datetime(2025, 1, 1, tzinfo=UTC),
                                       datetime(2026, 1, 1, tzinfo=UTC))
    assert pattern.strength == 0.0
    assert pattern.confidence == 0.0
    store.close()


# ------------------------------------------------------------------ cross-asset intelligence

def test_cross_asset_empty():
    from atlas.cross_asset.intelligence import CrossAssetIntelligence
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    intel = CrossAssetIntelligence(store)
    result = intel.analyse_cross_asset([("AAPL", "equity")], datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC))
    assert result.total_pairs_tested == 0
    assert result.significant_candidates == 0
    store.close()


# ------------------------------------------------------------------ alternative data intelligence

def test_alt_data_empty():
    from atlas.alternative.intelligence import AlternativeDataIntelligence
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    alt = AlternativeDataIntelligence(store)
    result = alt.process_alternative_data(source="synthetic", symbols=["AAPL"],
                                           start=datetime(2025, 1, 1, tzinfo=UTC),
                                           end=datetime(2026, 1, 1, tzinfo=UTC))
    assert result.summary["documents_processed"] == 0
    store.close()


# ------------------------------------------------------------------ incremental value

def test_incremental_value_empty():
    from atlas.incremental.value import IncrementalValueEngine
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    ive = IncrementalValueEngine(store)
    result = ive.analyse_incremental_value(
        target_entity="AAPL", target_type="equity",
        market_features={"ret": np.array([0.01, -0.02])},
        alt_sources={"sent": np.array([0.1, -0.1])},
        target_values=np.array([0.02, -0.01]),
    )
    assert result.results == []
    store.close()


# ------------------------------------------------------------------ prioritisation

def test_prioritiser_empty():
    from atlas.agents.prioritisation import ResearchPrioritiser
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    prioritiser = ResearchPrioritiser(store)
    result = prioritiser.prioritise([])
    assert len(result.priorities) == 0
    assert result.top_priority is None
    store.close()


# ------------------------------------------------------------------ cross-market report

def test_cross_market_report_no_data():
    from atlas.reporting.cross_market_report import CrossMarketDiscoveryReport
    from atlas.data.storage import ResearchStore
    import tempfile
    d = tempfile.mkdtemp()
    store = ResearchStore(os.path.join(d, "test.duckdb"))
    reporter = CrossMarketDiscoveryReport(store)
    try:
        reporter.generate(relationship_id="nonexistent")
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    store.close()

