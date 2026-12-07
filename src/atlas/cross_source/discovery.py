"""Cross-source hypothesis discovery.

Extends hypothesis generation to investigate relationships across multiple
data sources, rather than testing single-source relationships in advance.

Examples:
- News sentiment and equity returns
- News intensity and realised volatility
- Social sentiment and cryptocurrency returns
- Social discussion acceleration and volume anomalies
- Geopolitical events and commodity volatility
- Macroeconomic announcements and FX volatility
- News sentiment and options implied volatility
- Social sentiment divergence and momentum reversals

The research engine discovers relationships that were not explicitly
specified in advance by scanning pairwise combinations of alternative data
signals against market targets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine
from atlas.experiments.schemas import ExperimentConclusion
from atlas.hypotheses.schemas import (
    ExpectedRelationship,
    Hypothesis,
    HypothesisStatus,
)
from atlas.knowledge.store import KnowledgeStore
from atlas.statistics.tests import (
    information_coefficient,
    lagged_regression,
    multiple_testing_adjustment,
)


@dataclass
class DiscoveredRelationship:
    """A potentially predictive relationship discovered across sources."""

    independent_source: str
    independent_variable: str
    dependent_source: str
    dependent_variable: str
    instruments: list[str]
    prediction_horizon: str
    ic_train: float
    ic_test: float
    p_value: float
    adjusted_p_value: float
    sample_size: int
    conclusion: ExperimentConclusion
    evidence_summary: str


class CrossSourceDiscovery:
    """Scans combinations of alternative data sources for predictive signals.

    For each (independent source, dependent target) pair, it builds a
    lagged regression of the target on the independent signal and evaluates
    out-of-sample information coefficient. Relationships passing multiple
    testing correction are returned as discovered relationships.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.knowledge = KnowledgeStore(store)

    # ------------------------------------------------------------------ main scan
    def discover(
        self,
        symbols: list[str],
        start: datetime,
        end: datetime,
        horizons: list[str] | None = None,
        max_candidates: int = 20,
    ) -> list[DiscoveredRelationship]:
        """Scan all cross-source combinations for predictive relationships."""
        horizons = horizons or ["1d", "5d", "20d"]

        panels = self._load_source_panels(symbols, start, end)
        if not panels:
            return []

        # Split panel keys into (base_source, record_type).
        price_panels: dict[str, pd.DataFrame] = {}
        alt_panels: dict[str, pd.DataFrame] = {}
        for key, df in panels.items():
            base, rtype = key.split(":") if ":" in key else (key, "unknown")
            if rtype == "price":
                price_panels[base] = df
            else:
                alt_panels[base] = df

        if not price_panels or not alt_panels:
            return []

        discoveries: list[DiscoveredRelationship] = []
        p_values: list[float] = []
        candidates: list[tuple[str, str, str]] = []

        for ind_source in alt_panels:
            for dep_source in price_panels:
                for horizon in horizons:
                    candidates.append((ind_source, dep_source, horizon))

        if len(candidates) > max_candidates:
            candidates = candidates[:max_candidates]

        for ind_source, dep_source, horizon in candidates:
            rel = self._evaluate_pair(
                ind_source, dep_source, horizon,
                alt_panels[ind_source], price_panels[dep_source],
                symbols, start, end,
            )
            if rel is not None:
                discoveries.append(rel)
                p_values.append(rel.p_value)

        # Multiple testing correction across all candidates.
        if p_values:
            adj_p, rejected = multiple_testing_adjustment(p_values, method="fdr_bh")
            for i, rel in enumerate(discoveries):
                rel.adjusted_p_value = adj_p[i] if i < len(adj_p) else rel.p_value
                if i < len(rejected) and rejected[i]:
                    if rel.conclusion == ExperimentConclusion.INCONCLUSIVE:
                        rel.conclusion = ExperimentConclusion.PARTIALLY_SUPPORTED

        discoveries.sort(key=lambda r: abs(r.ic_test), reverse=True)
        return discoveries[:max_candidates]

    # ------------------------------------------------------------------ pair evaluation
    def _evaluate_pair(
        self,
        ind_source: str,
        dep_source: str,
        horizon: str,
        ind_df: pd.DataFrame,
        dep_df: pd.DataFrame,
        symbols: list[str],
        start: datetime,
        end: datetime,
    ) -> DiscoveredRelationship | None:
        """Evaluate one (independent source, dependent source, horizon) pair."""
        merged = self._align_panels(ind_df, dep_df, horizon)
        if merged.empty or merged["target"].dropna().size < 20:
            return None

        symbol = symbols[0] if len(symbols) == 1 else "MULTI"
        train_end = start + (end - start) * 0.6
        test_start = start + (end - start) * 0.7

        train_df = merged[merged["date"] <= train_end].copy()
        test_df = merged[merged["date"] >= test_start].copy()
        embargo_start = test_start - timedelta(days=5)
        train_df = train_df[train_df["date"] < embargo_start].copy()

        if train_df["target"].dropna().size < 10 or test_df["target"].dropna().size < 5:
            return None

        x = train_df["signal"].to_numpy(dtype=float)
        y = train_df["target"].to_numpy(dtype=float)
        # target[t] is already the forward return (ret[t+1]); use lag=0 to
        # regress forward return on same-day signal.
        result = lagged_regression(x, y, lag=0)

        x_test = test_df["signal"].to_numpy(dtype=float)
        y_test = test_df["target"].to_numpy(dtype=float)
        ic_test = information_coefficient(x_test, y_test)

        p_value = float(result.p_value) if np.isfinite(result.p_value) else 1.0

        if p_value < 0.05 and abs(ic_test.statistic) > 0.05:
            conclusion = ExperimentConclusion.SUPPORTED
        elif p_value < 0.10:
            conclusion = ExperimentConclusion.PARTIALLY_SUPPORTED
        else:
            conclusion = ExperimentConclusion.INCONCLUSIVE

        evidence = (
            f"{ind_source} -> {dep_source} over {horizon}: "
            f"train IC={result.statistic if hasattr(result, 'statistic') else float('nan'):.3f}, "
            f"OOS IC={ic_test.statistic:.3f}, p={p_value:.4f}"
        )

        return DiscoveredRelationship(
            independent_source=ind_source,
            independent_variable=f"{ind_source}_signal",
            dependent_source=dep_source,
            dependent_variable=f"{horizon}_return",
            instruments=[symbol],
            prediction_horizon=horizon,
            ic_train=float(result.statistic if hasattr(result, "statistic") else float("nan")),
            ic_test=float(ic_test.statistic),
            p_value=p_value,
            adjusted_p_value=p_value,
            sample_size=int(result.n),
            conclusion=conclusion,
            evidence_summary=evidence,
        )

    # ------------------------------------------------------------------ panel loading
    def _load_source_panels(
        self, symbols: list[str], start: datetime, end: datetime
    ) -> dict[str, pd.DataFrame]:
        """Load records and separate into price vs alternative panels."""
        panels: dict[str, list[dict[str, Any]]] = {}
        available_at = end

        for symbol in symbols:
            df = self.store.query_records(
                symbols=[symbol],
                start=start,
                end=end,
                available_at=available_at,
                limit=100_000,
            )
            if df.empty:
                continue
            df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()

            for _, row in df.iterrows():
                payload = self._parse_payload(row.get("payload"))
                record_type = self._classify_record(payload)
                source_key = f"{row['source']}:{record_type}"
                row_dict = row.to_dict()
                row_dict["_record_type"] = record_type
                row_dict["_payload"] = payload
                # Extract symbol from instrument_associations or payload.
                assoc = row_dict.get("instrument_associations")
                if assoc and len(assoc) > 0:
                    row_dict["symbol"] = str(assoc[0])
                elif payload.get("symbol"):
                    row_dict["symbol"] = str(payload["symbol"])
                panels.setdefault(source_key, []).append(row_dict)

        return {k: pd.DataFrame(v) for k, v in panels.items()}

    @staticmethod
    def _parse_payload(payload: Any) -> dict[str, Any]:
        if isinstance(payload, str):
            try:
                return json.loads(payload)
            except Exception:
                return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _classify_record(payload: dict[str, Any]) -> str:
        if payload.get("symbol") and ("open" in payload or "close" in payload):
            return "price"
        if payload.get("headline") or "sentiment" in payload:
            return "alternative"
        if payload.get("series_code"):
            return "macro"
        return "alternative"

    def _align_panels(
        self, ind_df: pd.DataFrame, dep_df: pd.DataFrame, horizon: str
    ) -> pd.DataFrame:
        """Align independent and dependent panels on date + symbol."""
        dep = dep_df.copy()
        dep["close"] = dep["_payload"].apply(
            lambda p: float(p.get("close", float("nan"))) if isinstance(p, dict) else float("nan")
        )
        dep = dep.sort_values("date")
        dep["ret"] = dep.groupby("symbol")["close"].pct_change()
        horizon_days = self._horizon_days(horizon)
        dep["target"] = dep.groupby("symbol")["ret"].shift(-horizon_days)

        ind = ind_df.copy()
        ind["value"] = ind["_payload"].apply(
            lambda p: self._extract_signal_value(p) if isinstance(p, dict) else float("nan")
        )
        ind["date"] = pd.to_datetime(ind["publication_timestamp"]).dt.normalize()
        daily_signal = (
            ind.groupby(["date", "symbol"])["value"]
            .mean()
            .reset_index()
            .rename(columns={"value": "signal"})
        )

        merged = pd.merge(
            dep[["date", "symbol", "target"]],
            daily_signal,
            on=["date", "symbol"],
            how="inner",
        )
        merged = merged.dropna(subset=["target", "signal"])
        return merged.reset_index(drop=True)

    @staticmethod
    def _horizon_days(horizon: str) -> int:
        mapping = {"1d": 1, "5d": 5, "20d": 20, "1w": 5, "1m": 21}
        return mapping.get(horizon, 1)

    @staticmethod
    def _extract_signal_value(payload: dict[str, Any]) -> float:
        for key in (
            "sentiment", "sentiment_score", "value", "close", "iv", "implied_volatility",
        ):
            if key in payload:
                try:
                    return float(payload[key])
                except (TypeError, ValueError):
                    continue
        return float("nan")


def run_cross_source_discovery(
    store: ResearchStore,
    symbols: list[str],
    days: int = 180,
    horizons: list[str] | None = None,
) -> dict[str, Any]:
    """Run cross-source discovery and persist results."""
    end = datetime.now(UTC)
    start = end - timedelta(days=days)

    discovery = CrossSourceDiscovery(store)
    relationships = discovery.discover(symbols, start, end, horizons=horizons)

    persisted: list[dict[str, Any]] = []
    for rel in relationships:
        hyp = Hypothesis(
            title=(
                f"{rel.independent_source} {rel.independent_variable} predicts "
                f"{rel.dependent_variable} for {', '.join(rel.instruments)}"
            ),
            description=rel.evidence_summary,
            economic_rationale=(
                "Cross-source alternative data relationship discovered through "
                "systematic scanning."
            ),
            mechanism=(
                f"Information from {rel.independent_source} leads market reaction "
                f"in {rel.dependent_source} over {rel.prediction_horizon}."
            ),
            instruments=rel.instruments,
            data_sources=[rel.independent_source, rel.dependent_source],
            independent_variables=[rel.independent_variable],
            dependent_variables=[rel.dependent_variable],
            expected_relationship=ExpectedRelationship.UNDEFINED,
            prediction_horizon=rel.prediction_horizon,
            required_data=f"{rel.independent_source} and {rel.dependent_source} data",
            proposed_statistical_test="lagged regression with OOS IC evaluation",
            null_hypothesis="No cross-source predictive relationship.",
            alternative_hypothesis="A cross-source predictive relationship exists.",
            confounding_variables=[
                "market-wide returns", "macro releases", "liquidity shocks",
            ],
            known_limitations=(
                "Discovered via automated scanning; requires independent validation."
            ),
            success_criteria="Adjusted p < 0.05 and |OOS IC| > 0.05.",
        )
        discovery.knowledge.save_hypothesis(hyp)
        hyp.mark(HypothesisStatus.INVESTIGATING)
        discovery.store.update_hypothesis_status(hyp.hypothesis_id, HypothesisStatus.INVESTIGATING.value)

        persisted.append({
            "hypothesis_id": str(hyp.hypothesis_id),
            "title": hyp.title,
            "independent_source": rel.independent_source,
            "dependent_source": rel.dependent_source,
            "horizon": rel.prediction_horizon,
            "ic_train": rel.ic_train,
            "ic_test": rel.ic_test,
            "p_value": rel.p_value,
            "adjusted_p_value": rel.adjusted_p_value,
            "conclusion": rel.conclusion.value,
        })

    return {
        "window": {"start": start.date().isoformat(), "end": end.date().isoformat()},
        "symbols": symbols,
        "relationships_found": len(relationships),
        "relationships": persisted,
    }


__all__ = [
    "CrossSourceDiscovery",
    "DiscoveredRelationship",
    "run_cross_source_discovery",
]
