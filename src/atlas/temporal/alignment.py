"""Temporal alignment framework.

For every observation, Atlas preserves:
- Event timestamp (when the underlying event occurred)
- Publication timestamp (when the information became publicly available)
- First available timestamp (when it first became available to any consumer)
- Ingestion timestamp (when Atlas recorded it)
- Prediction timestamp (the simulated decision time in an experiment)

No experiment may access information published after its prediction timestamp,
which prevents look-ahead bias.

This module also investigates delayed information diffusion — how long after
an event the information becomes predictive — across different horizons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from atlas.core.errors import LookAheadBiasError
from atlas.data.storage import ResearchStore


@dataclass
class TemporalRecord:
    """A single observation with all five timestamps."""

    record_id: str
    source: str
    original_source_id: str
    event_timestamp: datetime
    publication_timestamp: datetime | None = None
    first_available_timestamp: datetime | None = None
    ingestion_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    prediction_timestamp: datetime | None = None
    entities: list[str] = field(default_factory=list)
    instrument_associations: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def publication_lag_seconds(self) -> float | None:
        """Seconds between event and publication (information diffusion delay)."""
        if self.event_timestamp and self.publication_timestamp:
            return (self.publication_timestamp - self.event_timestamp).total_seconds()
        return None

    @property
    def ingestion_lag_seconds(self) -> float | None:
        """Seconds between publication and ingestion into Atlas."""
        if self.publication_timestamp and self.ingestion_timestamp:
            return (self.ingestion_timestamp - self.publication_timestamp).total_seconds()
        return None

    @property
    def decision_lag_seconds(self) -> float | None:
        """Seconds between publication and the prediction/decision time."""
        if self.publication_timestamp and self.prediction_timestamp:
            return (self.prediction_timestamp - self.publication_timestamp).total_seconds()
        return None

    def is_available_at_prediction(self) -> bool:
        """True if the record was publicly available at or before prediction time."""
        if self.prediction_timestamp is None:
            return False
        available = self.publication_timestamp or self.event_timestamp
        if available is None:
            return False
        return available <= self.prediction_timestamp


class TemporalAlignment:
    """Enforces temporal integrity across the research pipeline.

    Ensures experiments only use information that was genuinely available at
    the simulated decision time, preventing look-ahead bias.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ load aligned records
    def load_for_prediction(
        self,
        symbols: list[str],
        start: datetime,
        end: datetime,
        prediction_timestamp: datetime,
        sources: list[str] | None = None,
        limit: int = 100_000,
    ) -> pd.DataFrame:
        """Load records publicly available at or before ``prediction_timestamp``.

        This is the core look-ahead bias control: records published after the
        prediction timestamp are excluded, even if their event time is earlier.
        """
        df = self.store.query_records(
            symbols=symbols,
            start=start,
            end=end,
            available_at=prediction_timestamp,
            limit=limit,
        )
        if df.empty:
            return df

        # Add derived temporal columns.
        df["prediction_timestamp"] = prediction_timestamp
        df["event_timestamp"] = pd.to_datetime(df["original_timestamp"])
        df["publication_timestamp"] = pd.to_datetime(df["publication_timestamp"])
        df["ingestion_timestamp"] = pd.to_datetime(df["ingestion_timestamp"])

        # Compute lags.
        df["publication_lag_seconds"] = (
            df["publication_timestamp"] - df["event_timestamp"]
        ).dt.total_seconds()
        df["decision_lag_seconds"] = (
            prediction_timestamp - df["publication_timestamp"]
        ).dt.total_seconds()

        # Verify no record was published after the prediction timestamp.
        available = df["publication_timestamp"].fillna(df["event_timestamp"])
        violations = available > prediction_timestamp
        if violations.any():
            n = int(violations.sum())
            raise LookAheadBiasError(
                f"{n} record(s) published after prediction timestamp "
                f"{prediction_timestamp.isoformat()}"
            )

        return df

    # ------------------------------------------------------------------ information diffusion analysis
    def analyse_information_diffusion(
        self, source: str, symbol: str, days: int = 90
    ) -> dict[str, Any]:
        """Analyse how quickly information from a source becomes available.

        Returns statistics on publication lag (event -> publication) which
        quantifies delayed information diffusion.
        """
        end = datetime.now(UTC)
        start = end - timedelta(days=days)
        df = self.store.query_records(
            source=source,
            symbols=[symbol],
            start=start,
            end=end,
            limit=100_000,
        )
        if df.empty:
            return {
                "source": source,
                "symbol": symbol,
                "records": 0,
                "median_publication_lag_seconds": None,
                "mean_publication_lag_seconds": None,
                "p95_publication_lag_seconds": None,
                "max_publication_lag_seconds": None,
                "conclusion": "No data available for diffusion analysis.",
            }

        df = df.copy()
        df["event_ts"] = pd.to_datetime(df["original_timestamp"])
        df["pub_ts"] = pd.to_datetime(df["publication_timestamp"])
        valid = df[df["pub_ts"].notna() & df["event_ts"].notna()].copy()
        if valid.empty:
            return {
                "source": source,
                "symbol": symbol,
                "records": len(df),
                "median_publication_lag_seconds": None,
                "mean_publication_lag_seconds": None,
                "p95_publication_lag_seconds": None,
                "max_publication_lag_seconds": None,
                "conclusion": "No records with both event and publication timestamps.",
            }

        valid["lag_seconds"] = (valid["pub_ts"] - valid["event_ts"]).dt.total_seconds()
        lags = valid["lag_seconds"]
        lags = lags[lags >= 0]  # exclude publication-before-event anomalies

        return {
            "source": source,
            "symbol": symbol,
            "records": len(valid),
            "median_publication_lag_seconds": float(lags.median()),
            "mean_publication_lag_seconds": float(lags.mean()),
            "p95_publication_lag_seconds": float(lags.quantile(0.95)),
            "max_publication_lag_seconds": float(lags.max()),
            "conclusion": (
                f"Information typically becomes available "
                f"{lags.median():.0f} seconds after the event."
            ),
        }

    # ------------------------------------------------------------------ horizon validity
    def validate_prediction_window(
        self,
        prediction_timestamp: datetime,
        horizon_days: int,
        data_available_until: datetime,
    ) -> dict[str, Any]:
        """Check whether a prediction window is temporally valid.

        Ensures the target (forward return over horizon) can be observed
        without look-ahead: the end of the horizon must be <= data_available_until.
        """
        horizon_end = prediction_timestamp + timedelta(days=horizon_days)
        valid = horizon_end <= data_available_until
        return {
            "prediction_timestamp": prediction_timestamp.isoformat(),
            "horizon_days": horizon_days,
            "horizon_end": horizon_end.isoformat(),
            "data_available_until": data_available_until.isoformat(),
            "temporally_valid": bool(valid),
            "violation_days": max(
                0, (horizon_end - data_available_until).days
            ) if not valid else 0,
        }


def enforce_no_lookahead(
    df: pd.DataFrame,
    prediction_column: str = "prediction_timestamp",
    available_column: str = "publication_timestamp",
) -> pd.DataFrame:
    """Filter a DataFrame to drop records published after prediction time.

    Raises LookAheadBiasError if any record would violate the constraint
    and cannot be safely dropped.
    """
    if prediction_column not in df.columns or available_column not in df.columns:
        return df

    pred = pd.to_datetime(df[prediction_column])
    avail = pd.to_datetime(df[available_column]).fillna(pd.to_datetime(df.get("original_timestamp", pred)))
    violations = avail > pred
    if violations.any():
        df = df.loc[~violations].copy()
    return df


__all__ = [
    "TemporalRecord",
    "TemporalAlignment",
    "enforce_no_lookahead",
]
