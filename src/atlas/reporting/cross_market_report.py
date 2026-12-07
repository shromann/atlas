"""Cross-market research discovery reports.

Generates detailed reports for newly discovered cross-market relationships.
Every report includes:

- Relationship description
- Entities involved
- Proposed mechanism
- Data sources
- Temporal sequence
- Statistical methodology
- Incremental predictive value
- Out-of-sample results
- Regime sensitivity
- Contradicting evidence
- Replication results
- Potential trading applications
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from atlas.data.storage import ResearchStore
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.knowledge.leaderboard import AlphaLeaderboard, LeaderboardEntry
from atlas.knowledge.store import KnowledgeStore


class CrossMarketDiscoveryReport:
    """Generates a detailed cross-market research discovery report."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.knowledge = KnowledgeStore(store)
        self.leaderboard = AlphaLeaderboard(store)
        self.graph = MarketRelationshipGraph(store)

    def generate(
        self,
        relationship_id: str | None = None,
        source_entity: str | None = None,
        dest_entity: str | None = None,
    ) -> dict[str, Any]:
        """Generate a cross-market discovery report.

        Parameters
        ----------
        relationship_id: specific relationship edge ID to report on.
        source_entity, dest_entity: filter edges by these entities.

        Returns a serialisable report dict.
        """
        # Load graph edges.
        self.graph.load_graph()

        # Find the target edge.
        target_edge = None
        for u, v, data in self.graph._graph.edges(data=True):
            eid = str(data.get("edge_id", ""))
            if relationship_id and eid == relationship_id:
                target_edge = (u, v, data)
                break
            if source_entity and dest_entity:
                if u == source_entity and v == dest_entity:
                    target_edge = (u, v, data)
                    break

        if target_edge is None:
            # Try to find from leaderboard.
            if relationship_id:
                entry = self.leaderboard.get_entry(relationship_id)
                if entry:
                    return self._report_from_leaderboard_entry(entry)
            raise ValueError(
                f"No cross-market relationship found for {relationship_id or source_entity}/{dest_entity}"
            )

        u, v, data = target_edge
        return self._build_report_from_edge(u, v, data)

    def _build_report_from_edge(
        self,
        source_entity: str,
        dest_entity: str,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a report from a graph edge."""
        edge_id = str(data.get("edge_id", ""))
        relationship_type = str(data.get("relationship_type", ""))
        direction = str(data.get("direction", ""))
        statistical_strength = float(data.get("statistical_strength", 0.0))
        market_regime = data.get("market_regime")
        status = str(data.get("status", "untested"))

        # Get related experiments from leaderboard.
        lb_entries = self.leaderboard.list_entries()
        related_entries = [
            e for e in lb_entries
            if source_entity in e.instruments or dest_entity in e.instruments
        ]

        # Cross-market information from diffusion engine.
        diffusion_info = self._get_diffusion_info(source_entity, dest_entity)

        # Incremental value info.
        iv_info = self._get_incremental_value_info(source_entity, dest_entity)

        # Regime sensitivity.
        regime_sensitivity = self._compute_regime_sensitivity(
            source_entity, dest_entity
        )

        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "relationship": {
                "edge_id": edge_id,
                "source_entity": source_entity,
                "dest_entity": dest_entity,
                "relationship_type": relationship_type,
                "direction": direction,
                "statistical_strength": statistical_strength,
                "market_regime": market_regime,
                "status": status,
            },
            "entities_involved": [source_entity, dest_entity],
            "data_sources": self._infer_data_sources(relationship_type),
            "proposed_mechanism": self._infer_mechanism(
                source_entity, dest_entity, relationship_type
            ),
            "temporal_sequence": diffusion_info,
            "statistical_methodology": (
                "Cross-asset regression with transfer entropy, conditional "
                "mutual information, Granger causality, and cointegration "
                "tests. Out-of-sample information coefficient with "
                "multiple-testing correction (FDR-BH)."
            ),
            "incremental_predictive_value": iv_info,
            "out_of_sample_results": {
                "statistical_strength": statistical_strength,
                "related_leaderboard_entries": len(related_entries),
                "best_oos_ic": max(
                    (e.oos_information_coefficient or 0.0)
                    for e in related_entries
                ) if related_entries else None,
            },
            "regime_sensitivity": regime_sensitivity,
            "contradicting_evidence": self._get_contradicting_evidence(
                source_entity, dest_entity
            ),
            "replication_results": {
                "entry_count": len(related_entries),
                "replicated_count": sum(1 for e in related_entries if e.is_replicated),
                "statuses": [e.replication_status for e in related_entries],
            },
            "potential_trading_applications": self._trading_applications(
                source_entity, dest_entity, statistical_strength, status
            ),
            "important_caveats": [
                "Cross-market predictive association is not economic causation.",
                "Statistical significance is not a tradable edge.",
                "Regime-dependent relationships may not persist.",
                "Synthetic demonstration results must not be presented as validated strategies.",
                "Independent replication on unseen data is required.",
            ],
        }

    def _report_from_leaderboard_entry(
        self,
        entry: LeaderboardEntry,
    ) -> dict[str, Any]:
        """Build report from a leaderboard entry."""
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "relationship": {
                "edge_id": entry.entry_id,
                "source_entity": entry.instruments[0] if entry.instruments else "unknown",
                "dest_entity": entry.instruments[1] if len(entry.instruments) > 1 else "unknown",
                "relationship_type": "leaderboard_entry",
                "direction": "unknown",
                "statistical_strength": abs(entry.oos_information_coefficient or 0.0),
                "market_regime": entry.regime_sensitivity,
                "status": entry.replication_status,
            },
            "entities_involved": entry.instruments,
            "data_sources": entry.data_sources,
            "proposed_mechanism": (
                f"Cross-market relationship between {', '.join(entry.instruments)} "
                f"over {entry.prediction_horizon} horizon."
            ),
            "temporal_sequence": None,
            "statistical_methodology": "Cross-asset experimentation with OOS IC evaluation",
            "incremental_predictive_value": None,
            "out_of_sample_results": {
                "statistical_strength": abs(entry.oos_information_coefficient or 0.0),
                "oos_ic": entry.oos_information_coefficient,
                "adjusted_significance": entry.adjusted_significance,
            },
            "regime_sensitivity": entry.regime_sensitivity,
            "contradicting_evidence": [],
            "replication_results": {
                "status": entry.replication_status,
            },
            "potential_trading_applications": self._trading_applications(
                entry.instruments[0] if entry.instruments else "unknown",
                entry.instruments[1] if len(entry.instruments) > 1 else "unknown",
                abs(entry.oos_information_coefficient or 0.0),
                entry.replication_status,
            ),
            "important_caveats": [
                "Cross-market predictive association is not economic causation.",
                "Statistical significance is not a tradable edge.",
                "Independent replication on unseen data is required.",
            ],
        }

    def _infer_data_sources(self, relationship_type: str) -> list[str]:
        """Infer data sources from relationship type."""
        parts = relationship_type.split("_") if relationship_type else []
        sources = []
        for p in parts:
            if p in ("news", "social", "macro", "lse", "synthetic", "equity", "commodity", "fx"):
                sources.append(p)
        return sources or ["market_data", "alternative_data"]

    def _infer_mechanism(
        self,
        source: str,
        dest: str,
        rel_type: str,
    ) -> str:
        """Infer proposed economic mechanism."""
        return (
            f"Information flows from {source} to {dest} via {rel_type}. "
            f"Market participants react to {source}-based signals, "
            f"causing price movements in {dest} with a time lag. "
            f"This relationship should be validated out-of-sample before "
            f"any economic interpretation."
        )

    def _get_diffusion_info(
        self,
        source: str,
        dest: str,
    ) -> dict[str, Any] | None:
        """Get information diffusion info between entities."""
        df = self.store.list_information_diffusion(
            source_entity=source,
            destination_entity=dest,
        )
        if df.empty:
            return None
        row = df.iloc[0]
        return {
            "diffusion_type": row.get("diffusion_type"),
            "time_delay_seconds": row.get("time_delay_seconds"),
            "market_reaction_time_seconds": row.get("market_reaction_time_seconds"),
            "information_decay_half_life_seconds": row.get(
                "information_decay_half_life_seconds"
            ),
            "strength": float(row.get("strength", 0.0)),
            "confidence": float(row.get("confidence", 0.0)),
        }

    def _get_incremental_value_info(
        self,
        source: str,
        dest: str,
    ) -> dict[str, Any] | None:
        """Get incremental predictive value info."""
        df = self.store.list_incremental_predictive_value(
            target_entity=dest,
        )
        if df.empty:
            return None
        row = df.iloc[0]
        return {
            "baseline_ic": float(row.get("baseline_ic", 0.0)),
            "best_model_ic": float(
                max(
                    row.get("model_a_ic", 0.0) or 0.0,
                    row.get("model_b_ic", 0.0) or 0.0,
                    row.get("model_c_ic", 0.0) or 0.0,
                    row.get("model_d_ic", 0.0) or 0.0,
                )
            ),
            "ic_improvement": float(
                max(
                    row.get("ic_improvement_a", 0.0) or 0.0,
                    row.get("ic_improvement_b", 0.0) or 0.0,
                    row.get("ic_improvement_c", 0.0) or 0.0,
                    row.get("ic_improvement_d", 0.0) or 0.0,
                )
            ),
            "is_significant": bool(row.get("is_significant_improvement", False)),
        }

    def _compute_regime_sensitivity(
        self,
        source: str,
        dest: str,
    ) -> float | None:
        """Compute regime sensitivity for the relationship."""
        # Check graph edges for regime information.
        self.graph.load_graph()
        for _, v, data in self.graph._graph.edges(data=True):
            if u := data.get("_source"):
                pass
        # Simplified: check leaderboard entries.
        entries = self.leaderboard.list_entries()
        relevant = [
            e for e in entries
            if source in e.instruments and dest in e.instruments
        ]
        if not relevant:
            return None
        sensitivities = [
            e.regime_sensitivity for e in relevant
            if e.regime_sensitivity is not None
        ]
        if not sensitivities:
            return None
        return float(np.mean(sensitivities))

    def _get_contradicting_evidence(
        self,
        source: str,
        dest: str,
    ) -> list[dict[str, Any]]:
        """Get contradicting experimental evidence."""
        contradicting = []
        lb_entries = self.leaderboard.list_entries()
        for e in lb_entries:
            if source in e.instruments and dest in e.instruments:
                if not e.is_promising:
                    contradicting.append({
                        "entry_id": e.entry_id,
                        "conclusion": e.replication_status,
                        "oos_ic": e.oos_information_coefficient,
                        "adjusted_significance": e.adjusted_significance,
                    })
        return contradicting

    def _trading_applications(
        self,
        source: str,
        dest: str,
        strength: float,
        status: str,
    ) -> str:
        if status != "supported" or strength < 0.1:
            return (
                f"No trading application: relationship between {source} and "
                f"{dest} is not sufficiently supported (strength={strength:.3f}, "
                f"status={status})."
            )
        return (
            f"Potential cross-market trading application: monitor {source} "
            f"for signals that predict {dest} movements. Requires "
            f"backtesting with transaction costs, regime analysis, and "
            f"out-of-sample validation before any trading use."
        )


__all__ = [
    "CrossMarketDiscoveryReport",
]
