"""Tests for normalised records and the DuckDB research store."""

from datetime import UTC, datetime

import pandas as pd

from atlas.data.normalisation import (
    DataQuality,
    DataSource,
    InstrumentClass,
    NormalisedRecord,
    OHLCVRecord,
)
from atlas.data.storage import ResearchStore


def test_normalised_record_defaults():
    r = NormalisedRecord(
        source=DataSource.SYNTHETIC,
        original_source_id="abc-1",
        original_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert r.source == DataSource.SYNTHETIC
    assert r.data_quality == DataQuality.GOOD
    assert r.ingestion_timestamp is not None
    assert r.record_id is not None


def test_ohlcv_record():
    r = OHLCVRecord(
        source=DataSource.LSE,
        original_source_id="lse:AAPL:1",
        original_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        symbol="AAPL",
        timeframe="1d",
        open=100.0, high=101.0, low=99.0, close=100.5, volume=1e6,
        instrument_class=InstrumentClass.EQUITY,
    )
    assert r.symbol == "AAPL"
    assert r.instrument_class == InstrumentClass.EQUITY


def test_record_is_available_at():
    event = datetime(2026, 1, 1, tzinfo=UTC)
    published = datetime(2026, 1, 2, tzinfo=UTC)
    r = NormalisedRecord(
        source=DataSource.NEWS_DATA,
        original_source_id="n1",
        original_timestamp=event,
        publication_timestamp=published,
    )
    assert r.is_available_at(datetime(2026, 1, 2, tzinfo=UTC)) is True
    assert r.is_available_at(datetime(2026, 1, 1, tzinfo=UTC)) is False


def test_store_insert_and_query_records(tmp_path):
    db = tmp_path / "test.duckdb"
    store = ResearchStore(str(db))
    r = OHLCVRecord(
        source=DataSource.SYNTHETIC,
        original_source_id="s1",
        original_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        symbol="AAPL",
        timeframe="1d",
        open=100.0, high=101.0, low=99.0, close=100.5, volume=1e6,
        instrument_associations=["AAPL"],
    )
    store.insert_record(r)
    df = store.query_records(source="synthetic", symbols=["AAPL"], limit=10)
    assert len(df) == 1
    assert "AAPL" in df.iloc[0]["instrument_associations"]
    store.close()


def test_store_hypothesis_and_experiment(tmp_path):
    db = tmp_path / "test2.duckdb"
    store = ResearchStore(str(db))
    hid = store.insert_hypothesis({
        "title": "t", "description": "d", "economic_rationale": "r",
        "mechanism": "m", "instruments": ["AAPL"], "data_sources": ["synthetic"],
        "independent_variables": ["sentiment"], "dependent_variables": ["ret"],
        "prediction_horizon": "1d", "required_data": "rd",
        "proposed_statistical_test": "reg", "null_hypothesis": "h0",
        "alternative_hypothesis": "h1", "success_criteria": "sc",
        "status": "proposed",
    })
    assert hid is not None
    fetched = store.get_hypothesis(hid)
    assert fetched is not None
    assert fetched["title"] == "t"
    df = store.list_hypotheses()
    assert len(df) == 1

    eid = store.insert_experiment({
        "hypothesis_id": hid, "dataset_version": "1",
        "feature_configuration": {}, "training_period": {"start": "2026-01-01", "end": "2026-02-01"},
        "test_period": {"start": "2026-02-01", "end": "2026-03-01"},
        "statistical_methodology": "reg", "conclusion": "supported",
    })
    store.insert_result(eid, "sharpe", 1.5, metadata={"m": 1})
    exps = store.list_experiments(hid)
    assert len(exps) == 1
    store.close()


def test_store_parquet_export(tmp_path):
    db = tmp_path / "test3.duckdb"
    store = ResearchStore(str(db))
    store.insert_record(OHLCVRecord(
        source=DataSource.SYNTHETIC, original_source_id="s2",
        original_timestamp=datetime(2026, 1, 1, tzinfo=UTC),
        symbol="AAPL", timeframe="1d", open=1.0, high=1.0, low=1.0, close=1.0, volume=1.0,
    ))
    out = tmp_path / "out.parquet"
    store.to_parquet("raw_records", str(out))
    assert out.exists()
    store.close()


def test_feature_engine_outputs_known_columns():
    import numpy as np

    from atlas.features.engine import FeatureEngine
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=n, freq="D"),
        "symbol": "AAPL",
        "close": 100 + np.cumsum(rng.normal(0, 1, n)),
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "volume": rng.lognormal(10, 0.5, n),
    })
    fe = FeatureEngine()
    out = fe.compute(df, features=["return_1d", "sma_20", "realised_vol_20"])
    assert "return_1d" in out.columns
    assert "sma_20" in out.columns
    assert "realised_vol_20" in out.columns
    assert out["return_1d"].notna().sum() == n - 1


def test_backtest_metrics_shapes():
    import numpy as np

    from atlas.backtesting.engine import BacktestConfig, BacktestEngine
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    price = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 100)))
    prices = pd.DataFrame({"date": dates, "symbol": "AAPL", "close": price})
    signal = (rng.normal(0, 1, 100) > 0).astype(int) * 2 - 1
    signals = pd.DataFrame({"date": dates, "symbol": "AAPL", "signal": signal})
    cfg = BacktestConfig(symbols=["AAPL"], start=dates[0].date(), end=dates[-1].date())
    res = BacktestEngine().run("bt1", prices, signals, cfg)
    assert "sharpe_ratio" in res.metrics
    assert "max_drawdown" in res.metrics
    assert "final_equity" in res.metrics
    assert res.metrics["final_equity"] > 0
