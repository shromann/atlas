"""Research campaign dashboard and reports for Phase 9.

Generates comprehensive campaign-level reports that display:

- Active research campaigns
- Hypotheses generated
- Experiments completed
- Hypotheses rejected
- Candidate discoveries
- Replication status
- Incremental predictive value
- Validated strategies
- Research budget utilisation
- Provider health
- Current data coverage

Clearly distinguishes exploratory research from independently validated findings.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from atlas.data.storage import ResearchStore
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.knowledge.leaderboard import AlphaLeaderboard
from atlas.knowledge.store import KnowledgeStore


class CampaignDashboard:
    """Produces a comprehensive research campaign dashboard."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.knowledge = KnowledgeStore(store)
        self.leaderboard = AlphaLeaderboard(store)
        self.graph = MarketRelationshipGraph(store)

    # ------------------------------------------------------------------ full dashboard
    def generate_dashboard(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a comprehensive research campaign dashboard.

        Parameters
        ----------
        campaign_id: Optional campaign ID to filter campaign-level results.
            If None, shows all campaigns.
        """
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "campaign_id": campaign_id,
            "campaigns": self._campaign_summary(campaign_id=campaign_id),
            "hypotheses": self._hypothesis_summary(campaign_id=campaign_id),
            "experiments": self._experiment_summary(campaign_id=campaign_id),
            "leaderboard": self.leaderboard.summary(),
            "validation_pipeline": self._pipeline_summary(campaign_id=campaign_id),
            "replication": self._replication_summary(campaign_id=campaign_id),
            "incremental_value": self._incremental_value_summary(campaign_id=campaign_id),
            "provider_health": self._provider_health_summary(),
            "data_coverage": self._data_coverage_summary(),
        }

    # ------------------------------------------------------------------ sections
    def _campaign_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_research_campaigns()
        if campaign_id is not None:
            df = df[df["campaign_id"].astype(str) == str(campaign_id)]
        if df.empty:
            return {"total": 0, "by_status": {}, "entries": []}
        by_status: dict[str, int] = {}
        entries = []
        for _, row in df.iterrows():
            status = str(row.get("status", "unknown"))
            by_status[status] = by_status.get(status, 0) + 1
            entries.append({
                "campaign_id": str(row["campaign_id"]),
                "name": str(row.get("name", "")),
                "objective": str(row.get("objective", ""))[:100],
                "instruments": list(row.get("instruments") or []),
                "data_sources": list(row.get("data_sources") or []),
                "status": status,
                "created_timestamp": str(row.get("created_timestamp", "")),
            })
        return {
            "total": len(df),
            "by_status": by_status,
            "entries": entries,
        }

    def _hypothesis_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_hypotheses()
        if df.empty:
            return {"total": 0, "by_status": {}}
        if campaign_id is not None:
            campaign = self.store.get_research_campaign(campaign_id)
            if campaign is not None:
                insts = campaign.get("instruments", [])
                if isinstance(insts, list):
                    df = df[
                        df["instruments"].apply(
                            lambda x: any(i in x for i in insts)
                            if isinstance(x, list)
                            else False
                        )
                    ]
        by_status: dict[str, int] = {}
        for _, row in df.iterrows():
            status = str(row.get("status", "unknown"))
            by_status[status] = by_status.get(status, 0) + 1
        return {
            "total": len(df),
            "by_status": by_status,
        }

    def _experiment_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_experiments()
        if df.empty:
            return {"total": 0, "by_conclusion": {}}
        if campaign_id is not None:
            campaign = self.store.get_research_campaign(campaign_id)
            if campaign is not None:
                insts = campaign.get("instruments", [])
                if isinstance(insts, list):
                    hyps = self.store.list_hypotheses()
                    if not hyps.empty:
                        hyps_in_campaign = hyps[
                            hyps["instruments"].apply(
                                lambda x: any(i in x for i in insts)
                                if isinstance(x, list)
                                else False
                            )
                        ]
                        if not hyps_in_campaign.empty:
                            df = df[
                                df["hypothesis_id"].isin(
                                    hyps_in_campaign["hypothesis_id"]
                                )
                            ]
        by_conclusion: dict[str, int] = {}
        for _, row in df.iterrows():
            status = str(row.get("conclusion", "unknown"))
            by_conclusion[status] = by_conclusion.get(status, 0) + 1
        return {
            "total": len(df),
            "by_conclusion": by_conclusion,
        }

    def _pipeline_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        from atlas.validation.pipeline import ValidationPipeline
        pipeline = ValidationPipeline(self.store)
        return pipeline.pipeline_summary(campaign_id=campaign_id)

    def _replication_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_replication_results()
        if df.empty:
            return {"total": 0, "by_status": {}}
        if campaign_id is not None:
            campaign = self.store.get_research_campaign(campaign_id)
            if campaign is not None:
                insts = campaign.get("instruments", [])
                if isinstance(insts, list):
                    df = df[df["instrument"].isin(insts)]
        by_status: dict[str, int] = {}
        for _, row in df.iterrows():
            status = str(row.get("replication_status", "unknown"))
            by_status[status] = by_status.get(status, 0) + 1
        return {
            "total": len(df),
            "by_status": by_status,
        }

    def _incremental_value_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_incremental_predictive_value()
        if df.empty:
            return {"total": 0, "significant_improvements": 0}
        if campaign_id is not None:
            campaign = self.store.get_research_campaign(campaign_id)
            if campaign is not None:
                insts = campaign.get("instruments", [])
                if isinstance(insts, list):
                    df = df[df["target_entity"].isin(insts)]
        sig = sum(1 for _, row in df.iterrows() if bool(row.get("is_significant_improvement", False)))
        return {
            "total": len(df),
            "significant_improvements": sig,
        }

    def _provider_health_summary(self) -> dict[str, Any]:
        df = self.store.list_provider_health()
        if df.empty:
            return {"total": 0, "healthy": 0, "unhealthy": 0}
        healthy = sum(1 for _, row in df.iterrows() if bool(row.get("healthy", False)))
        return {
            "total": len(df),
            "healthy": int(healthy),
            "unhealthy": int(len(df) - healthy),
        }

    def _data_coverage_summary(self) -> dict[str, Any]:
        df = self.store.list_data_quality_reports()
        if df.empty:
            return {"total": 0, "sufficient_for_research": 0}
        sufficient = sum(
            1 for _, row in df.iterrows()
            if float(row.get("quality_score", 0.0)) > 0.5
        )
        return {
            "total": len(df),
            "sufficient_for_research": int(sufficient),
        }

    # ------------------------------------------------------------------ markdown
    def to_markdown(self, dashboard: dict[str, Any]) -> str:
        lines = [
            "# Atlas Campaign Dashboard",
            f"Generated: {dashboard['generated_at']}",
            "",
        ]

        # Campaigns
        campaigns = dashboard.get("campaigns", {})
        lines.extend([
            "## Research Campaigns",
            f"Total: {campaigns.get('total', 0)}",
        ])
        if campaigns.get("by_status"):
            lines.append("By status:")
            for status, count in campaigns["by_status"].items():
                lines.append(f"  - {status}: {count}")
        lines.append("")

        # Hypotheses
        hyps = dashboard.get("hypotheses", {})
        lines.extend([
            "## Hypotheses",
            f"Total: {hyps.get('total', 0)}",
        ])
        if hyps.get("by_status"):
            lines.append("By status:")
            for status, count in hyps["by_status"].items():
                lines.append(f"  - {status}: {count}")
        lines.append("")

        # Experiments
        exps = dashboard.get("experiments", {})
        lines.extend([
            "## Experiments",
            f"Total: {exps.get('total', 0)}",
        ])
        if exps.get("by_conclusion"):
            lines.append("By conclusion:")
            for conclusion, count in exps["by_conclusion"].items():
                lines.append(f"  - {conclusion}: {count}")
        lines.append("")

        # Leaderboard
        lb = dashboard.get("leaderboard", {})
        lines.extend([
            "## Alpha Leaderboard",
            f"Total entries: {lb.get('total_entries', 0)}",
            f"Promising: {lb.get('promising', 0)}",
            f"Replicated: {lb.get('replicated', 0)}",
            f"Pending replication: {lb.get('pending_replication', 0)}",
        ])
        if lb.get("top_entry"):
            te = lb["top_entry"]
            lines.extend([
                f"Top entry: {te.get('title', 'N/A')}",
                f"  OOS IC: {te.get('oos_ic', 'N/A')}",
                f"  Adjusted p: {te.get('adjusted_significance', 'N/A')}",
            ])
        lines.append("")

        # Pipeline
        pipeline = dashboard.get("validation_pipeline", {})
        lines.extend([
            "## Validation Pipeline",
            f"Total entries: {pipeline.get('total_entries', 0)}",
            f"Fully validated: {pipeline.get('fully_validated', 0)}",
        ])
        if pipeline.get("by_stage"):
            lines.append("By stage:")
            for stage, count in pipeline["by_stage"].items():
                lines.append(f"  - {stage}: {count}")
        lines.append("")

        # Replication
        repl = dashboard.get("replication", {})
        lines.extend([
            "## Independent Replication",
            f"Total: {repl.get('total', 0)}",
        ])
        if repl.get("by_status"):
            lines.append("By status:")
            for status, count in repl["by_status"].items():
                lines.append(f"  - {status}: {count}")
        lines.append("")

        # Provider health
        ph = dashboard.get("provider_health", {})
        lines.extend([
            "## Provider Health",
            f"Total: {ph.get('total', 0)}",
            f"Healthy: {ph.get('healthy', 0)}",
            f"Unhealthy: {ph.get('unhealthy', 0)}",
        ])
        lines.append("")

        # Data coverage
        dc = dashboard.get("data_coverage", {})
        lines.extend([
            "## Data Coverage",
            f"Total reports: {dc.get('total', 0)}",
            f"Sufficient for research: {dc.get('sufficient_for_research', 0)}",
        ])
        lines.append("")

        lines.append("## Important Caveats")
        lines.append("- Statistical significance is not a tradable edge.")
        lines.append("- Independent replication is required before any economic claim.")
        lines.append("- Offline synthetic-demonstration results must not be presented as validated strategies.")
        lines.append("")

        return "\n".join(lines)


__all__ = [
    "CampaignDashboard",
]
