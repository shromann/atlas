"""Cross-asset intelligence research workflows.

Investigates relationships between asset classes:

- Oil prices and energy equities
- Interest rates and equity valuations
- Currency movements and international equities
- Commodity movements and mining companies
- Bitcoin and technology equities
- Treasury yields and volatility indices
- Credit spreads and equity volatility
- Options implied volatility and subsequent realised volatility

The system autonomously identifies candidate relationships from available
data — examples are not hardcoded as established relationships.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from atlas.data.storage import ResearchStore
from atlas.diffusion.diffusion_engine import DiffusionEngine
from atlas.experiments.engine import ExperimentationEngine
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.statistics.information_theoretic import (
    transfer_entropy,
)
from atlas.statistics.tests import (
    cointegration_test,
    granger_causality,
    information_coefficient,
    multiple_testing_adjustment,
)
from atlas.temporal.alignment import TemporalAlignment


@dataclass
class CrossAssetCandidate:
    """A candidate cross-asset relationship."""

    asset_a: str
    asset_a_type: str
    asset_b: str
    asset_b_type: str
    relationship_type: str
    direction: str
    estimated_lag: int | None
    correlation: float
    transfer_entropy: float
    conditional_mi: float
    p_value: float
    adjusted_p_value: float
    is_significant: bool
    market_regime: str | None
    evidence_summary: str


@dataclass
class CrossAssetAnalysisResult:
    """Result of cross-asset intelligence analysis."""

    candidates: list[CrossAssetCandidate]
    total_pairs_tested: int
    significant_candidates: int
    regime_dependent: int
    summary: dict[str, Any]


class CrossAssetIntelligence:
    """Research workflows for cross-asset relationship discovery.

    Autonomously identifies candidate relationships between asset classes
    from available data, using correlation, transfer entropy, conditional
    mutual information, cointegration, and Granger causality.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.graph = MarketRelationshipGraph(store)
        self.diffusion = DiffusionEngine(store)
        self.temporal = TemporalAlignment(store)

    # ------------------------------------------------------------------ main analysis
    def analyse_cross_asset(
        self,
        assets: list[tuple[str, str]],  # (asset, asset_type)
        start: datetime,
        end: datetime,
        max_pairs: int = 30,
    ) -> CrossAssetAnalysisResult:
        """Analyse cross-asset relationships across all asset pairs.

        For each pair of assets, runs correlation, transfer entropy,
        conditional MI, cointegration, and Granger causality tests.
        Candidates passing multiple testing correction are returned.
        """
        panels: dict[tuple[str, str], pd.DataFrame] = {}
        available_at = end

        for asset, asset_type in assets:
            df = self.store.query_records(
                source="lse",
                symbols=[asset],
                start=start,
                end=end,
                available_at=available_at,
                limit=100_000,
            )
            if df.empty:
                continue
            df = df.copy()
            df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
            df = df.sort_values("date")
            closes = []
            for p in df["payload"]:
                try:
                    d = __import__("json").loads(p) if isinstance(p, str) else p
                    closes.append(float(d.get("close", float("nan"))))
                except Exception:
                    closes.append(float("nan"))
            df["close"] = closes
            df = df.dropna(subset=["close"])
            if len(df) < 30:
                continue
            df["ret"] = df["close"].pct_change()
            panels[(asset, asset_type)] = df

        if len(panels) < 2:
            return CrossAssetAnalysisResult(
                candidates=[],
                total_pairs_tested=0,
                significant_candidates=0,
                regime_dependent=0,
                summary={"error": "Insufficient assets with data"},
            )

        candidates: list[CrossAssetCandidate] = []
        p_values: list[float] = []
        pair_list: list[tuple[tuple[str, str], tuple[str, str]]] = []

        asset_list = list(panels.items())
        for i, (key_a, df_a) in enumerate(asset_list):
            for key_b, df_b in asset_list[i + 1 :]:
                pair_list.append((key_a, key_b))
                if len(pair_list) > max_pairs:
                    break
            if len(pair_list) > max_pairs:
                break

        for (asset_a, type_a), (asset_b, type_b) in pair_list:
            cand = self._evaluate_asset_pair(
                asset_a, type_a, panels[(asset_a, type_a)],
                asset_b, type_b, panels[(asset_b, type_b)],
            )
            if cand is not None:
                candidates.append(cand)
                p_values.append(cand.p_value)

        # Multiple testing correction.
        if p_values:
            adj_p, rejected = multiple_testing_adjustment(
                p_values, method="fdr_bh"
            )
            for i, cand in enumerate(candidates):
                cand.adjusted_p_value = adj_p[i] if i < len(adj_p) else cand.p_value
                if i < len(rejected) and rejected[i]:
                    cand.is_significant = True

        # Check regime dependence for significant candidates.
        regime_dependent = 0
        for cand in candidates:
            if cand.is_significant:
                regime_dep = self._check_regime_dependence(
                    cand.asset_a, cand.asset_b, start, end
                )
                if regime_dep:
                    regime_dependent += 1

        candidates.sort(key=lambda c: abs(c.correlation), reverse=True)

        return CrossAssetAnalysisResult(
            candidates=candidates,
            total_pairs_tested=len(pair_list),
            significant_candidates=sum(1 for c in candidates if c.is_significant),
            regime_dependent=regime_dependent,
            summary={
                "assets_analysed": len(panels),
                "pairs_tested": len(pair_list),
                "significant": sum(1 for c in candidates if c.is_significant),
                "regime_dependent": regime_dependent,
            },
        )

    # ------------------------------------------------------------------ pair evaluation
    def _evaluate_asset_pair(
        self,
        asset_a: str,
        type_a: str,
        df_a: pd.DataFrame,
        asset_b: str,
        type_b: str,
        df_b: pd.DataFrame,
    ) -> CrossAssetCandidate | None:
        """Evaluate one cross-asset pair."""
        # Align on date.
        merged = pd.merge(
            df_a[["date", "ret"]],
            df_b[["date", "ret"]],
            on="date",
            suffixes=("_a", "_b"),
            how="inner",
        )
        if len(merged) < 20:
            return None

        ret_a = merged["ret_a"].to_numpy(dtype=float)
        ret_b = merged["ret_b"].to_numpy(dtype=float)

        mask = np.isfinite(ret_a) & np.isfinite(ret_b)
        ret_a, ret_b = ret_a[mask], ret_b[mask]
        if len(ret_a) < 10:
            return None

        # Correlation.
        corr = float(np.corrcoef(ret_a, ret_b)[0, 1])

        # Transfer entropy both directions.
        te_ab, te_ab_p = transfer_entropy(ret_a, ret_b, lag=1, k=1)
        te_ba, te_ba_p = transfer_entropy(ret_b, ret_a, lag=1, k=1)
        te = max(te_ab, te_ba)

        # Conditional MI: does A predict B beyond B's own past?
        b_lag1 = np.roll(ret_b, 1)
        b_lag1[0] = 0.0
        cmi, cmi_p = __import__(
            "atlas.statistics.information_theoretic",
            fromlist=["conditional_mutual_information"],
        ).conditional_mutual_information(ret_a, ret_b, b_lag1, k=1)

        # Granger causality.
        gr = granger_causality(ret_a, ret_b, max_lag=5)

        # Cointegration.
        coint = cointegration_test(ret_a, ret_b)

        # Information coefficient.
        ic = information_coefficient(ret_a, ret_b)

        # P-value: use the best of Granger causality and CI.
        p_values_list = [gr.min_p_value]
        if cmi_p is not None:
            p_values_list.append(cmi_p)
        p_value = float(min(p_values_list))

        # Direction: which leads?
        if te_ab >= te_ba:
            direction = "a->b"
            best_te = te_ab
        else:
            direction = "b->a"
            best_te = te_ba

        # Estimated lag from cross-correlation.
        cc = self._cross_corr_lag(ret_a, ret_b, max_lag=5)
        estimated_lag = abs(cc["best_lag"])

        # Market regime.
        regime = self._current_regime(asset_a, df_a)

        # Significance.
        is_significant = bool(p_value < 0.05 and abs(corr) > 0.1)

        evidence = (
            f"{asset_a} <-> {asset_b}: corr={corr:.3f}, "
            f"TE={best_te:.3f}, CMI={cmi:.3f}, "
            f"Granger p={gr.min_p_value:.4f}, "
            f"Cointegration p={coint.p_value:.4f}"
        )

        return CrossAssetCandidate(
            asset_a=asset_a,
            asset_a_type=type_a,
            asset_b=asset_b,
            asset_b_type=type_b,
            relationship_type=f"{type_a}_{type_b}",
            direction=direction,
            estimated_lag=estimated_lag,
            correlation=corr,
            transfer_entropy=float(best_te),
            conditional_mi=float(cmi) if cmi is not None else float("nan"),
            p_value=p_value,
            adjusted_p_value=p_value,
            is_significant=is_significant,
            market_regime=regime,
            evidence_summary=evidence,
        )

    # ------------------------------------------------------------------ helpers
    def _cross_corr_lag(
        self, x: np.ndarray, y: np.ndarray, max_lag: int = 5
    ) -> dict[str, Any]:
        n = min(x.size, y.size)
        if n < max_lag + 5:
            return {"best_lag": 0, "best_corr": 0.0}
        x, y = x[:n], y[:n]
        best_lag = 0
        best_corr = 0.0
        for lag in range(-max_lag, max_lag + 1):
            if lag < 0:
                xs, ys = x[-lag:], y[: n + lag]
            elif lag > 0:
                xs, ys = x[: n - lag], y[lag:]
            else:
                xs, ys = x, y
            m = min(xs.size, ys.size)
            if m < 3:
                continue
            c = float(np.corrcoef(xs[:m], ys[:m])[0, 1])
            if np.isfinite(c) and abs(c) > abs(best_corr):
                best_corr = c
                best_lag = lag
        return {"best_lag": best_lag, "best_corr": best_corr}

    def _current_regime(self, asset: str, df: pd.DataFrame) -> str | None:
        try:
            prices = df.set_index("date")["close"]
            prices.name = asset
            volume = df.set_index("date")["volume"] if "volume" in df.columns else None
            from atlas.regimes.detection import classify_regimes
            results = classify_regimes(prices, volume)
            for regs in results.values():
                if regs:
                    return regs[-1].regime_label
        except Exception:  # pragma: no cover
            pass
        return None

    def _check_regime_dependence(
        self,
        asset_a: str,
        asset_b: str,
        start: datetime,
        end: datetime,
    ) -> bool:
        """Check if a cross-asset relationship is regime-dependent.

        Splits data into regimes and checks if the relationship holds
        differently across regimes.
        """
        try:
            df_a = self.store.query_records(
                source="lse", symbols=[asset_a], start=start, end=end,
                limit=100_000,
            )
            if df_a.empty:
                return False
            df_a = df_a.copy()
            df_a["date"] = pd.to_datetime(df_a["original_timestamp"]).dt.normalize()
            df_a = df_a.sort_values("date")
            closes_a = []
            for p in df_a["payload"]:
                try:
                    d = __import__("json").loads(p) if isinstance(p, str) else p
                    closes_a.append(float(d.get("close", float("nan"))))
                except Exception:
                    closes_a.append(float("nan"))
            df_a["close"] = closes_a
            df_a = df_a.dropna(subset=["close"])
            df_a["ret"] = df_a["close"].pct_change()
            prices_a = df_a.set_index("date")["close"]
            prices_a.name = asset_a

            from atlas.regimes.detection import classify_regimes
            regimes = classify_regimes(prices_a)
            regime_labels = []
            for regs in regimes.values():
                for r in regs:
                    regime_labels.append((r.start_date, r.regime_label))

            if len(regime_labels) < 2:
                return False

            # Check if correlation differs across regimes.
            df_b = self.store.query_records(
                source="lse", symbols=[asset_b], start=start, end=end,
                limit=100_000,
            )
            if df_b.empty:
                return False
            df_b = df_b.copy()
            df_b["date"] = pd.to_datetime(df_b["original_timestamp"]).dt.normalize()
            df_b = df_b.sort_values("date")
            closes_b = []
            for p in df_b["payload"]:
                try:
                    d = __import__("json").loads(p) if isinstance(p, str) else p
                    closes_b.append(float(d.get("close", float("nan"))))
                except Exception:
                    closes_b.append(float("nan"))
            df_b["close"] = closes_b
            df_b = df_b.dropna(subset=["close"])
            df_b["ret"] = df_b["close"].pct_change()

            merged = pd.merge(
                df_a[["date", "ret"]], df_b[["date", "ret"]],
                on="date", suffixes=("_a", "_b"), how="inner",
            )
            if len(merged) < 10:
                return False

            merged["ret_a"] = pd.to_numeric(merged["ret_a"], errors="coerce")
            merged["ret_b"] = pd.to_numeric(merged["ret_b"], errors="coerce")
            merged = merged.dropna(subset=["ret_a", "ret_b"])

            # Assign regime to each date.
            regime_map = {}
            for start_d, label in regime_labels:
                regime_map[start_d] = label

            merged["regime"] = merged["date"].map(regime_map)
            merged = merged.dropna(subset=["regime"])

            if merged["regime"].nunique() < 2:
                return False

            # Compare correlations across regimes.
            corrs = []
            for label, group in merged.groupby("regime"):
                if len(group) >= 5:
                    c = float(group["ret_a"].corr(group["ret_b"]))
                    if np.isfinite(c):
                        corrs.append((label, c))

            if len(corrs) < 2:
                return False

            corr_values = [c for _, c in corrs]
            return float(max(corr_values) - min(corr_values)) > 0.2

        except Exception:  # pragma: no cover - best effort
            return False

    # ------------------------------------------------------------------ persistence
    def persist_candidates(
        self,
        result: CrossAssetAnalysisResult,
    ) -> list[str]:
        """Persist cross-asset candidates to the graph and database."""
        edge_ids: list[str] = []
        for cand in result.candidates:
            if not cand.is_significant:
                continue
            edge_id = self.store.insert_cross_asset_relationship({
                "asset_a": cand.asset_a,
                "asset_a_type": cand.asset_a_type,
                "asset_b": cand.asset_b,
                "asset_b_type": cand.asset_b_type,
                "relationship_type": cand.relationship_type,
                "direction": cand.direction,
                "estimated_lag": cand.estimated_lag,
                "correlation": cand.correlation,
                "transfer_entropy": cand.transfer_entropy,
                "conditional_mutual_information": cand.conditional_mi,
                "p_value": cand.p_value,
                "adjusted_p_value": cand.adjusted_p_value,
                "market_regime": cand.market_regime,
                "is_significant": cand.is_significant,
            })
            edge_ids.append(str(edge_id))

            # Also add to the relationship graph.
            self.graph._add_to_graph(__import__(
                "atlas.graph.relationship_graph",
                fromlist=["GraphEdge"],
            ).GraphEdge(
                edge_id=str(edge_id),
                source_entity=cand.asset_a,
                source_type=cand.asset_a_type,
                dest_entity=cand.asset_b,
                dest_type=cand.asset_b_type,
                relationship_type=cand.relationship_type,
                direction=cand.direction,
                estimated_lag=cand.estimated_lag,
                statistical_strength=abs(cand.correlation),
                confidence_interval_lower=None,
                confidence_interval_upper=None,
                market_regime=cand.market_regime,
                supporting_experiments=1,
                contradicting_experiments=0,
                last_validation=datetime.now(UTC),
                status="supported",
            ))

        return edge_ids


__all__ = [
    "CrossAssetIntelligence",
    "CrossAssetCandidate",
    "CrossAssetAnalysisResult",
]
