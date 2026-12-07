"""Discovery reports for promising predictive relationships.

Each report explains:

* What was discovered.
* Why the relationship might exist (economic rationale).
* Which datasets were used.
* Statistical methodology.
* Evidence supporting the hypothesis.
* Evidence contradicting the hypothesis.
* Out-of-sample results.
* Known limitations.
* Potential trading applications.
* Recommended follow-up experiments.

Reports clearly separate predictive relationships from executable trading
strategies and never overstate synthetic demonstration results.
"""

from __future__ import annotations

from typing import Any

from atlas.data.storage import ResearchStore
from atlas.knowledge.leaderboard import AlphaLeaderboard, LeaderboardEntry
from atlas.knowledge.store import KnowledgeStore


class DiscoveryReport:
    """Generates a detailed report for a single discovery."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.knowledge = KnowledgeStore(store)
        self.leaderboard = AlphaLeaderboard(store)

    def generate(
        self,
        entry: LeaderboardEntry | None = None,
        hypothesis_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a discovery report.

        Parameters
        ----------
        entry: leaderboard entry to report on.
        hypothesis_id: alternative way to specify the hypothesis.

        Returns a serialisable report dict.
        """
        if entry is None and hypothesis_id is None:
            raise ValueError("Either entry or hypothesis_id must be provided.")

        if entry is None:
            entry = self.leaderboard.get_entry_by_hypothesis(hypothesis_id or "")
            if entry is None:
                raise ValueError(f"No leaderboard entry for hypothesis {hypothesis_id}")

        hyp = self.store.get_hypothesis(entry.hypothesis_id)
        if hyp is None:
            raise ValueError(f"No hypothesis found for {entry.hypothesis_id}")

        experiments = self.store.list_experiments(entry.hypothesis_id)
        exp_list: list[dict[str, Any]] = []
        if not experiments.empty:
            for _, row in experiments.iterrows():
                exp_list.append({
                    "experiment_id": str(row.get("experiment_id")),
                    "conclusion": row.get("conclusion"),
                    "p_value": row.get("p_value"),
                    "adjusted_significance": row.get("adjusted_significance"),
                    "sample_size": row.get("sample_size"),
                    "effect_size": row.get("effect_size"),
                    "oos_ic": row.get("predictive_performance", {}).get("oos_ic")
                    if isinstance(row.get("predictive_performance"), dict)
                    else None,
                    "created_timestamp": str(row.get("created_timestamp")),
                })

        supporting = [e for e in exp_list if e.get("conclusion") == "supported"]
        contradicting = [
            e for e in exp_list if e.get("conclusion") in ("rejected", "inconclusive")
        ]

        return {
            "generated_at": datetime_now().isoformat(),
            "entry": {
                "entry_id": entry.entry_id,
                "hypothesis_id": entry.hypothesis_id,
                "title": entry.title,
                "instruments": entry.instruments,
                "data_sources": entry.data_sources,
                "prediction_horizon": entry.prediction_horizon,
                "sample_size": entry.sample_size,
                "effect_size": entry.effect_size,
                "adjusted_significance": entry.adjusted_significance,
                "oos_information_coefficient": entry.oos_information_coefficient,
                "predictive_stability": entry.predictive_stability,
                "regime_sensitivity": entry.regime_sensitivity,
                "net_sharpe_ratio": entry.net_sharpe_ratio,
                "max_drawdown": entry.max_drawdown,
                "transaction_cost_bps": entry.transaction_cost_bps,
                "replication_status": entry.replication_status,
                "is_promising": entry.is_promising,
                "is_replicated": entry.is_replicated,
            },
            "hypothesis": {
                "title": hyp.get("title"),
                "description": hyp.get("description"),
                "economic_rationale": hyp.get("economic_rationale"),
                "mechanism": hyp.get("mechanism"),
                "null_hypothesis": hyp.get("null_hypothesis"),
                "alternative_hypothesis": hyp.get("alternative_hypothesis"),
                "confounding_variables": hyp.get("confounding_variables"),
                "known_limitations": hyp.get("known_limitations"),
                "success_criteria": hyp.get("success_criteria"),
                "status": hyp.get("status"),
            },
            "what_was_discovered": _summarise_discovery(entry, hyp),
            "why_it_might_exist": hyp.get("economic_rationale", ""),
            "datasets_used": entry.data_sources,
            "statistical_methodology": hyp.get("proposed_statistical_test", ""),
            "evidence_supporting": supporting,
            "evidence_contradicting": contradicting,
            "out_of_sample_results": {
                "oos_information_coefficient": entry.oos_information_coefficient,
                "adjusted_significance": entry.adjusted_significance,
                "sample_size": entry.sample_size,
            },
            "known_limitations": hyp.get("known_limitations", ""),
            "potential_trading_applications": _trading_applications(entry),
            "recommended_follow_up": _follow_up(entry, exp_list),
            "important_caveats": [
                "Statistical significance is not a tradable edge.",
                "This is a predictive relationship, not an executable strategy.",
                "Synthetic demonstration results must not be presented as validated strategies.",
                "Independent replication on unseen data is required before any economic claim.",
            ],
        }

    def to_markdown(self, report: dict[str, Any]) -> str:
        lines = [
            f"# Discovery Report: {report['entry']['title']}",
            f"Generated: {report['generated_at']}",
            "",
            "## Summary",
            f"- Entry ID: {report['entry']['entry_id']}",
            f"- Hypothesis ID: {report['entry']['hypothesis_id']}",
            f"- Instruments: {', '.join(report['entry']['instruments'])}",
            f"- Data sources: {', '.join(report['entry']['data_sources'])}",
            f"- Prediction horizon: {report['entry']['prediction_horizon']}",
            f"- Sample size: {report['entry']['sample_size']}",
            f"- Adjusted significance: {report['entry']['adjusted_significance']}",
            f"- OOS information coefficient: {report['entry']['oos_information_coefficient']}",
            f"- Replication status: {report['entry']['replication_status']}",
            f"- Promising: {report['entry']['is_promising']}",
            f"- Replicated: {report['entry']['is_replicated']}",
            "",
            "## What Was Discovered",
            report["what_was_discovered"],
            "",
            "## Why It Might Exist",
            report["why_it_might_exist"],
            "",
            "## Datasets Used",
            ", ".join(report["datasets_used"]),
            "",
            "## Statistical Methodology",
            report["statistical_methodology"],
            "",
            "## Evidence Supporting",
        ]
        if not report["evidence_supporting"]:
            lines.append("- None.")
        else:
            for e in report["evidence_supporting"]:
                lines.append(
                    f"- Experiment {str(e.get('experiment_id', ''))[:8]}: "
                    f"conclusion={e.get('conclusion')}, p={e.get('p_value')}, "
                    f"adjusted_p={e.get('adjusted_significance')}, "
                    f"OOS IC={e.get('oos_ic')}"
                )
        lines.extend([
            "",
            "## Evidence Contradicting",
        ])
        if not report["evidence_contradicting"]:
            lines.append("- None.")
        else:
            for e in report["evidence_contradicting"]:
                lines.append(
                    f"- Experiment {str(e.get('experiment_id', ''))[:8]}: "
                    f"conclusion={e.get('conclusion')}, p={e.get('p_value')}"
                )
        lines.extend([
            "",
            "## Out-of-Sample Results",
            f"- OOS IC: {report['out_of_sample_results']['oos_information_coefficient']}",
            f"- Adjusted significance: {report['out_of_sample_results']['adjusted_significance']}",
            f"- Sample size: {report['out_of_sample_results']['sample_size']}",
            "",
            "## Known Limitations",
            report["known_limitations"],
            "",
            "## Potential Trading Applications",
            report["potential_trading_applications"],
            "",
            "## Recommended Follow-Up",
            report["recommended_follow_up"],
            "",
            "## Important Caveats",
        ])
        for caveat in report["important_caveats"]:
            lines.append(f"- {caveat}")
        lines.append("")
        return "\n".join(lines)


def datetime_now():
    from datetime import UTC, datetime

    return datetime.now(UTC)


def _summarise_discovery(entry: LeaderboardEntry, hyp: dict[str, Any]) -> str:
    return (
        f"A predictive relationship was detected between "
        f"{', '.join(entry.data_sources)} and {', '.join(entry.instruments)} "
        f"over a {entry.prediction_horizon} horizon. "
        f"The out-of-sample information coefficient is "
        f"{entry.oos_information_coefficient:.3f} with adjusted significance "
        f"{entry.adjusted_significance}. "
        f"{hyp.get('description', '')}"
    )


def _trading_applications(entry: LeaderboardEntry) -> str:
    if not entry.is_promising:
        return "None — relationship does not meet preliminary alpha criteria."
    horizon = entry.prediction_horizon
    return (
        f"Potential application: {entry.title}. "
        f"Could inform directional or volatility positioning over a "
        f"{horizon} horizon. "
        "Requires backtesting with transaction costs before any trading use."
    )


def _follow_up(entry: LeaderboardEntry, experiments: list[dict[str, Any]]) -> str:
    if entry.replication_status != "pending":
        return "Replication status already set; review latest validation results."
    n = len(experiments)
    return (
        f"Independently replicate on unseen data across {n or 'multiple'} "
        "experiments. Test across market regimes (bull/bear, high/low "
        "volatility) and estimate transaction-cost-adjusted Sharpe before "
        "considering any trading application."
    )


__all__ = ["DiscoveryReport"]
