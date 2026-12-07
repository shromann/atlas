"""Strategy discovery engine for Phase 10.

Discovers candidate trading strategies from existing research findings:

- Statistically supported hypotheses from experiments
- Cross-market relationships from the relationship graph
- Information diffusion patterns
- Volatility regime predictions
- Macro event signals
- News sentiment signals
- Social sentiment signals

Each discovered strategy is a falsifiable proposition with explicit
entry/exit criteria, position sizing, and risk limits.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
import uuid

import numpy as np

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.diffusion.diffusion_engine import DiffusionEngine
from atlas.knowledge.leaderboard import AlphaLeaderboard
from atlas.knowledge.store import KnowledgeStore


class StrategyDiscoveryError(AtlasError):
    """Raised when strategy discovery fails."""


@dataclass
class StrategyCandidate:
    """A candidate trading strategy discovered from research findings."""

    strategy_id: str
    strategy_name: str
    strategy_family: str  # directional, volatility, cross-asset, alternative-data, microstructure
    instruments: list[str]
    data_sources: list[str]
    prediction_horizon: str
    economic_rationale: str
    mechanism: str
    entry_conditions: str
    exit_conditions: str
    direction: str  # long, short, market-neutral
    position_sizing: str
    stop_loss: float | None
    take_profit: float | None
    rebalance_frequency: str
    statistical_significance: float
    out_of_sample_ic: float
    sample_size: int
    supporting_experiments: list[str]
    confidence_score: float  # 0..1
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class DiscoveryResult:
    """Result of a strategy discovery run."""

    candidates: list[StrategyCandidate]
    candidates_discovered: int
    strategies_passed_filter: int
    summary: dict[str, Any]


class StrategyDiscoveryEngine:
    """Discovers candidate trading strategies from research findings."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.graph = MarketRelationshipGraph(store)
        self.diffusion = None  # Will be initialized lazily
        self.leaderboard = AlphaLeaderboard(store)
        self.knowledge = KnowledgeStore(store)

    # ------------------------------------------------------------------ main discovery
    def discover(
        self,
        instruments: list[str] | None = None,
        max_candidates: int = 50,
        min_ic: float = 0.05,
        min_adjusted_significance: float = 0.05,
    ) -> DiscoveryResult:
        """Discover candidate strategies from research findings.

        Parameters
        ----------
        instruments: Optional filter by instrument symbols.
        max_candidates: Maximum number of candidates to return.
        min_ic: Minimum out-of-sample information coefficient.
        min_adjusted_significance: Minimum adjusted p-value significance.

        Returns
        -------
        DiscoveryResult with discovered candidates.
        """
        candidates: list[StrategyCandidate] = []

        # 1. Discover from statistically supported hypotheses
        hyp_candidates = self._discover_from_hypotheses(
            instruments=instruments,
            min_ic=min_ic,
            min_adjusted_significance=min_adjusted_significance,
        )
        candidates.extend(hyp_candidates)

        # 2. Discover from cross-market relationships
        graph_candidates = self._discover_from_graph(
            instruments=instruments,
            min_ic=min_ic,
        )
        candidates.extend(graph_candidates)

        # 3. Discover from information diffusion
        diffusion_candidates = self._discover_from_diffusion(
            instruments=instruments,
            min_ic=min_ic,
        )
        candidates.extend(diffusion_candidates)

        # 4. Deduplicate by strategy name
        seen = set()
        unique_candidates = []
        for c in candidates:
            key = (c.strategy_name, c.instruments[0] if c.instruments else "")
            if key not in seen:
                seen.add(key)
                candidates.append(c)

        # Sort by confidence score
        candidates.sort(key=lambda c: c.confidence_score, reverse=True)

        # Limit
        candidates = candidates[:max_candidates]

        return DiscoveryResult(
            candidates=candidates,
            candidates_discovered=len(candidates),
            strategies_passed_filter=len(candidates),
            summary={
                "candidates_discovered": len(candidates),
                "instruments_analyzed": len(instruments) if instruments else 0,
                "min_ic": min_ic,
                "min_adjusted_significance": min_adjusted_significance,
            },
        )

    # ------------------------------------------------------------------ hypothesis-based discovery
    def _discover_from_hypotheses(
        self,
        instruments: list[str] | None,
        min_ic: float,
        min_adjusted_significance: float,
    ) -> list[StrategyCandidate]:
        """Discover strategies from statistically supported hypotheses."""
        from atlas.data.storage import ResearchStore

        candidates: list[StrategyCandidate] = []

        # Get supported experiments
        exps = self.store.list_experiments()
        if df.empty:
            return candidates

        for _, row in df.iterrows():
            if row.get("conclusion") != "supported":
                continue

            hyp_id = str(row.get("hypothesis_id"))
            hyp = self.store.get_hypothesis(hyp_id)
            if hyp is None:
                continue

            # Check instruments filter
            hyp_instruments = list(hyp.get("instruments") or [])
            if instruments and not any(i in insts for i in hyp_instruments):
                continue

            # Check statistical significance
            p_value = row.get("p_value")
            adj_p = row.get("adjusted_significance")
            if adj_p is None or adj_p > min_adjusted_significance:
                continue

            # Check information coefficient
            perf = row.get("predictive_performance", {})
            if isinstance(perf, dict):
                ic = float(perf.get("oos_ic", float("nan")))
            else:
                ic = float("nan")
            if np.isnan(ic) or abs(ic) < min_ic:
                continue

            # Build strategy candidate
            candidates.append(StrategyCandidate(
                strategy_id=str(uuid4()),
                strategy_name=f"{hyp.get('title', 'Unknown')} strategy",
                strategy_family="directional",
                instruments=hyp_instruments,
                data_sources=list(hyp.get("data_sources") or []),
                prediction_horizon=str(hyp.get("prediction_horizon", "1d")),
                economic_rationale=str(hyp.get("economic_rationale", "")),
                mechanism=str(hyp.get("mechanism", "")),
                entry_conditions=f"{hyp.get('independent_variables', ['unknown'])[0] if hyp.get('independent_variables') else 'signal'} > 0",
                exit_conditions=f"{hyp.get('independent_variables', ['unknown'])[0] if hyp.get('independent_variables') else 'signal'} <= 0",
                direction="long/short",
                position_sizing="equal_weight",
                stop_loss=None,
                take_profit=None,
                rebalance_frequency=campaign.prediction_horizons[0] if campaign.prediction_horizons else "1d",
                statistical_significance=float(adj_p) if adj_p else 0.0,
                out_of_sample_ic=float(ic) if np.isfinite(ic) else 0.0,
                sample_size=int(row.get("sample_size", 0)),
                supporting_experiments=[str(row.get("experiment_id"))],
                confidence_score=float(min(abs(ic), 1.0) * (1.0 - adj_p) if adj_p else 0.0),
            ))

        return candidates

    # ------------------------------------------------------------------ graph-based discovery
    def _discover_from_graph(
        self,
        instruments: list[str] | None,
        min_ic: float,
    ) -> list[StrategyCandidate]:
        """Discover strategies from cross-market relationships in the graph."""
        self.graph.load_graph()
        candidates: list[StrategyCandidate] = []

        for u, v, data in self.graph._graph.edges(data=True):
            # Check instrument filter
            if instruments and u not in instruments and v not in instruments:
                continue

            strength = float(data.get("statistical_strength", 0.0))
            if strength < min_ic:
                continue

            status = str(data.get("status", "untested"))
            if status != "supported":
                continue

            candidates.append(StrategyCandidate(
                strategy_id=str(uuid4()),
                strategy_name=f"Cross-asset: {u} -> {v}",
                strategy_family="cross-asset",
                instruments=[u, v],
                data_sources=["lse", "newsdata"],
                prediction_horizon="1d",
                economic_rationale=f"Cross-asset relationship between {u} and {v}",
                mechanism=f"Information flows from {u} to {v} via {data.get('relationship_type', 'unknown')} relationship",
                entry_conditions=f"{u} signal > 0",
                exit_conditions=f"{u} signal <= 0",
                direction="long/short",
                position_sizing="equal_weight",
                stop_loss=None,
                take_profit=None,
                rebalance_frequency="1d",
                statistical_significance=strength,
                out_of_sample_ic=strength,
                sample_size=0,
                supporting_experiments=[str(data.get("edge_id", ""))],
                confidence_score=strength,
            ))

        return candidates

    # ------------------------------------------------------------------ diffusion-based discovery
    def _discover_from_diffusion(
        self,
        instruments: list[str] | None,
        min_ic: float,
    ) -> list[StrategyCandidate]:
        """Discover strategies from information diffusion patterns."""
        df = self.store.list_information_diffusion()
        if df.empty:
            return []

        candidates: list[StrategyCandidate] = []
        for _, row in df.iterrows():
            source = str(row.get("source_entity", ""))
            dest = str(row.get("destination_entity", ""))

            if instruments and source not in instruments and dest not in instruments:
                continue

            strength = float(row.get("strength", 0.0))
            if strength < min_ic:
                continue

            candidates.append(StrategyCandidate(
                strategy_id=str(uuid4()),
                strategy_name=f"Diffusion: {source} -> {dest}",
                strategy_family="alternative-data",
                instruments=[source, dest] if dest else [source],
                data_sources=["newsdata", "twscrape"],
                prediction_horizon="1d",
                economic_rationale=f"Information diffusion from {source} to {dest}",
                mechanism=f"Information flows from {source} ({str(row.get('source_type', 'unknown'))}) to {dest}",
                entry_conditions=f"{source} signal > 0",
                exit_conditions=f"{source} signal <= 0",
                direction="long/short",
                position_sizing="equal_weight",
                stop_loss=None,
                take_profit=None,
                rebalance_frequency="1d",
                statistical_significance=strength,
                out_of_sample_ic=strength,
                sample_size=0,
                supporting_experiments=[str(row.get("diffusion_id", ""))],
                confidence_score=float(strength),
            ))

        return candidates


__all__ = [
    "StrategyDiscoveryEngine",
    "StrategyCandidate",
    "DiscoveryResult",
]
