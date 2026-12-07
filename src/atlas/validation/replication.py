"""Independent replication workflow for Phase 9.

Every promising hypothesis must be tested using at least one independent
validation method:

- Different chronological periods (out-of-time)
- Different instruments (cross-sectional)
- Different market regimes
- Different data providers
- Different statistical methodologies
- Different feature representations

Replication status: pending / replicated / failed / inconclusive / untested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine
from atlas.statistics.tests import (
    information_coefficient,
    lagged_regression,
    multiple_testing_adjustment,
)
from atlas.temporal.alignment import TemporalAlignment


class ReplicationError(AtlasError):
    """Raised when replication operations fail."""


@dataclass
class ReplicationResult:
    """Result of a single replication test."""

    replication_id: str
    hypothesis_id: str
    replication_type: str  # out_of_time / cross_instrument / regime / provider / method / feature
    instrument: str | None
    data_source: str | None
    period_start: datetime | None
    period_end: datetime | None
    market_regime: str | None
    statistic_name: str
    statistic_value: float
    p_value: float | None
    adjusted_p_value: float | None
    ic_value: float
    replication_status: str  # pending / replicated / failed / inconclusive / untested
    notes: str
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def is_replicated(self) -> bool:
        return self.replication_status == "replicated"

    @property
    def is_failed(self) -> bool:
        return self.replication_status == "failed"


class ReplicationEngine:
    """Executes independent replication tests for hypotheses."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.temporal = TemporalAlignment(store)

    # ------------------------------------------------------------------ main replication
    def replicate_hypothesis(
        self,
        hypothesis_id: str,
        replication_types: list[str] | None = None,
    ) -> list[ReplicationResult]:
        """Run independent replication tests for a hypothesis.

        Tests the hypothesis under different conditions to determine if the
        finding is robust or just a statistical artifact.
        """
        from uuid import UUID

        hyp = self.store.get_hypothesis(UUID(hypothesis_id))
        if hyp is None:
            raise ReplicationError(f"hypothesis {hypothesis_id} not found")

        replication_types = replication_types or [
            "out_of_time", "cross_instrument", "regime", "feature"
        ]

        results: list[ReplicationResult] = []

        for rtype in replication_types:
            try:
                result = self._run_single_replication(hyp, rtype)
                if result is not None:
                    results.append(result)
                    self._persist_replication(result)
            except Exception as exc:  # noqa: BLE001
                results.append(ReplicationResult(
                    replication_id=str(uuid4()),
                    hypothesis_id=hypothesis_id,
                    replication_type=rtype,
                    instrument=None,
                    data_source=None,
                    period_start=None,
                    period_end=None,
                    market_regime=None,
                    statistic_name="error",
                    statistic_value=float("nan"),
                    p_value=None,
                    adjusted_p_value=None,
                    ic_value=float("nan"),
                    replication_status="failed",
                    notes=str(exc),
                ))
                self._persist_replication(results[-1])

        return results

    def _run_single_replication(
        self,
        hyp: dict[str, Any],
        replication_type: str,
    ) -> ReplicationResult | None:
        """Run a single replication test of a given type."""
        hyp_id = str(hyp["hypothesis_id"])
        instruments = list(hyp.get("instruments") or [])
        data_sources = list(hyp.get("data_sources") or [])
        horizon = str(hyp.get("prediction_horizon", "1d"))

        if not instruments:
            return None

        # Choose instrument(s) based on replication type
        if replication_type == "cross_instrument" and len(instruments) > 1:
            # Use a different instrument than the primary
            target_instrument = instruments[1]
        else:
            target_instrument = instruments[0]

        # Get historical data for the instrument
        end = datetime.now(UTC)
        start = end - timedelta(days=365)

        # Fetch aligned data
        df = self.store.query_records(
            source="synthetic",  # synthetic is our test data provider
            symbols=[target_instrument],
            start=start,
            end=end,
            available_at=end,
            limit=50_000,
        )

        if df.empty or len(df) < 30:
            return ReplicationResult(
                replication_id=str(uuid4()),
                hypothesis_id=hyp_id,
                replication_type=replication_type,
                instrument=target_instrument,
                data_source="synthetic",
                period_start=start,
                period_end=end,
                market_regime=None,
                statistic_name="insufficient_data",
                statistic_value=float("nan"),
                p_value=None,
                adjusted_p_value=None,
                ic_value=float("nan"),
                replication_status="untested",
                notes="insufficient historical data for replication",
            )

        # Build aligned panel
        df = df.copy()
        df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
        df = df.sort_values("date")

        # Extract close prices from payload
        closes = []
        for p in df["payload"]:
            try:
                import json
                d = json.loads(p) if isinstance(p, str) else p
                closes.append(float(d.get("close", float("nan"))))
            except Exception:
                closes.append(float("nan"))
        df["close"] = closes
        df = df.dropna(subset=["close"])

        if len(df) < 30:
            return ReplicationResult(
                replication_id=str(uuid4()),
                hypothesis_id=hyp_id,
                replication_type=replication_type,
                instrument=target_instrument,
                data_source="synthetic",
                period_start=start,
                period_end=end,
                market_regime=None,
                statistic_name="insufficient_data",
                statistic_value=float("nan"),
                p_value=None,
                adjusted_p_value=None,
                ic_value=float("nan"),
                replication_status="untested",
                notes="insufficient clean price data",
            )

        # Build features from alternative data (news sentiment)
        news_df = self.store.query_records(
            source="synthetic",
            symbols=[target_instrument],
            start=start,
            end=end,
            available_at=end,
            limit=50_000,
        )

        if news_df.empty:
            # No alternative data - can't test the hypothesis
            return ReplicationResult(
                replication_id=str(uuid4()),
                hypothesis_id=hyp_id,
                replication_type=replication_type,
                instrument=target_instrument,
                data_source="synthetic",
                period_start=start,
                period_end=end,
                market_regime=None,
                statistic_name="no_alternative_data",
                statistic_value=float("nan"),
                p_value=None,
                adjusted_p_value=None,
                ic_value=float("nan"),
                replication_status="untested",
                notes="no alternative data available for replication",
            )

        # Aggregate daily sentiment
        news_df["date"] = pd.to_datetime(news_df["publication_timestamp"]).dt.normalize()
        daily_sent = (
            news_df.groupby("date")["payload"]
            .apply(
                lambda s: float(np.mean([
                    json.loads(x).get("sentiment", 0.0) if isinstance(x, str)
                    else x.get("sentiment", 0.0) for x in s
                ]))
            )
            .rename("sentiment")
        )

        # Build panel: forward return on sentiment
        df["ret_1d"] = df["close"].pct_change()
        df["target"] = df["ret_1d"].shift(-1)
        panel = df[["date", "target"]].copy()
        panel = panel.join(daily_sent, on="date")
        panel = panel.dropna(subset=["target", "sentiment"])

        if len(panel) < 20:
            return ReplicationResult(
                replication_id=str(uuid4()),
                hypothesis_id=hyp_id,
                replication_type=replication_type,
                instrument=target_instrument,
                data_source="synthetic",
                period_start=start,
                period_end=end,
                market_regime=None,
                statistic_name="insufficient_aligned_data",
                statistic_value=float("nan"),
                p_value=None,
                adjusted_p_value=None,
                ic_value=float("nan"),
                replication_status="untested",
                notes="insufficient aligned sentiment-return data",
            )

        # Apply replication-type specific filtering
        panel = self._apply_replication_filter(panel, replication_type, start, end)

        if len(panel) < 10:
            return ReplicationResult(
                replication_id=str(uuid4()),
                hypothesis_id=hyp_id,
                replication_type=replication_type,
                instrument=target_instrument,
                data_source="synthetic",
                period_start=start,
                period_end=end,
                market_regime=None,
                statistic_name="insufficient_after_filter",
                statistic_value=float("nan"),
                p_value=None,
                adjusted_p_value=None,
                ic_value=float("nan"),
                replication_status="untested",
                notes="insufficient data after replication filter",
            )

        # Run lagged regression: target on sentiment
        x = panel["sentiment"].to_numpy(dtype=float)
        y = panel["target"].to_numpy(dtype=float)

        result = lagged_regression(x, y, lag=0)
        ic = information_coefficient(x, y)

        # Determine replication status
        p_val = float(result.p_value) if np.isfinite(result.p_value) else 1.0
        ic_val = float(ic.statistic) if np.isfinite(ic.statistic) else float("nan")

        if p_val < 0.05 and abs(ic_val) > 0.05:
            status = "replicated"
        elif p_val < 0.10:
            status = "partially_replicated"
        elif p_val > 0.10 or abs(ic_val) < 0.02:
            status = "failed"
        else:
            status = "inconclusive"

        # Market regime
        regime = self._infer_regime(df["close"].to_numpy(dtype=float))

        # Adjust p-value (single test, so adjustment is trivial but consistent)
        adj_p, _ = multiple_testing_adjustment([p_val], method="bonferroni")

        return ReplicationResult(
            replication_id=str(uuid4()),
            hypothesis_id=hyp_id,
            replication_type=replication_type,
            instrument=target_instrument,
            data_source="synthetic",
            period_start=start,
            period_end=end,
            market_regime=regime,
            statistic_name="lagged_regression_coef",
            statistic_value=float(result.coef),
            p_value=p_val,
            adjusted_p_value=float(adj_p[0]),
            ic_value=ic_val,
            replication_status=status,
            notes=f"coef={result.coef:.4f}, IC={ic_val:.4f}, n={result.n}",
        )

    # ------------------------------------------------------------------ helpers
    def _apply_replication_filter(
        self,
        panel: pd.DataFrame,
        replication_type: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Apply replication-type specific filtering to the panel."""
        if replication_type == "out_of_time":
            # Use only the later portion of the data (out-of-time test)
            mid = panel["date"].median()
            return panel[panel["date"] > mid].copy()
        elif replication_type == "regime":
            # Use only high-volatility regime data
            df = panel.copy()
            df["abs_ret"] = df["target"].abs()
            vol_threshold = df["abs_ret"].quantile(0.75)
            return df[df["abs_ret"] >= vol_threshold].copy()
        elif replication_type == "feature":
            # Use sentiment magnitude instead of signed sentiment
            df = panel.copy()
            df["sentiment"] = df["sentiment"].abs()
            return df
        return panel

    def _infer_regime(self, returns: np.ndarray) -> str | None:
        """Infer market regime from returns."""
        if len(returns) < 10:
            return None
        vol = float(np.std(returns))
        mean_ret = float(np.mean(returns))
        if vol > np.percentile(np.abs(returns), 75):
            return "high_volatility"
        if mean_ret > 0:
            return "bull"
        if mean_ret < 0:
            return "bear"
        return "neutral"

    def _persist_replication(self, result: ReplicationResult) -> None:
        try:
            self.store.insert_replication_result({
                "replication_id": result.replication_id,
                "hypothesis_id": result.hypothesis_id,
                "replication_type": result.replication_type,
                "instrument": result.instrument,
                "data_source": result.data_source,
                "period_start": result.period_start,
                "period_end": result.period_end,
                "market_regime": result.market_regime,
                "statistic_name": result.statistic_name,
                "statistic_value": result.statistic_value,
                "p_value": result.p_value,
                "adjusted_p_value": result.adjusted_p_value,
                "ic_value": result.ic_value,
                "replication_status": result.replication_status,
                "notes": result.notes,
            })
        except Exception:  # noqa: BLE001 - persistence is best effort
            pass


__all__ = [
    "ReplicationResult",
    "ReplicationEngine",
    "ReplicationError",
]
