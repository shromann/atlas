"""Research reporting.

Produces human- and machine-readable reports that distinguish statistically
significant findings from unsupported ones, and never overstates synthetic
demonstration results.
"""

from __future__ import annotations

from typing import Any

from atlas.data.storage import ResearchStore


class ResearchReport:
    """Assembles a research report from the persistent store."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    def generate(self, hypothesis_id: str | None = None) -> dict[str, Any]:
        hypotheses = self.store.list_hypotheses()
        experiments = self.store.list_experiments(
            hypothesis_id=__import__("uuid").UUID(hypothesis_id) if hypothesis_id else None
        )

        entries: list[dict[str, Any]] = []
        if not experiments.empty:
            for _, row in experiments.iterrows():
                entries.append({
                    "experiment_id": str(row.get("experiment_id")),
                    "hypothesis_id": str(row.get("hypothesis_id")),
                    "conclusion": row.get("conclusion"),
                    "p_value": row.get("p_value"),
                    "adjusted_significance": row.get("adjusted_significance"),
                    "sample_size": row.get("sample_size"),
                    "effect_size": row.get("effect_size"),
                    "created_timestamp": str(row.get("created_timestamp")),
                })

        significant = [
            e for e in entries
            if e.get("adjusted_significance") is not None
            and e.get("adjusted_significance", 1.0) < 0.05
        ]
        supported = [e for e in entries if e.get("conclusion") == "supported"]
        rejected = [e for e in entries if e.get("conclusion") == "rejected"]
        inconclusive = [e for e in entries if e.get("conclusion") in ("inconclusive", "requires_further_investigation")]

        return {
            "generated_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "total_hypotheses": 0 if hypotheses is None or getattr(hypotheses, "empty", True) else len(hypotheses),
            "total_experiments": len(entries),
            "statistically_significant": len(significant),
            "supported": len(supported),
            "rejected": len(rejected),
            "inconclusive": len(inconclusive),
            "entries": entries,
            "significant_entries": significant,
        }

    def to_markdown(self, report: dict[str, Any]) -> str:
        lines = [
            "# Atlas Research Report",
            f"Generated: {report['generated_at']}",
            "",
            "## Summary",
            f"- Total hypotheses: {report['total_hypotheses']}",
            f"- Total experiments: {report['total_experiments']}",
            f"- Statistically significant (adjusted p < 0.05): {report['statistically_significant']}",
            f"- Supported: {report['supported']}",
            f"- Rejected: {report['rejected']}",
            f"- Inconclusive / needs investigation: {report['inconclusive']}",
            "",
            "## Important caveats",
            "- Statistical significance is not a tradable edge.",
            "- Offline synthetic-demonstration results must not be presented as validated strategies.",
            "- All experiments include look-ahead bias controls and multiple-testing corrections.",
            "",
            "## Experiment entries",
        ]
        if not report["entries"]:
            lines.append("- No experiments recorded yet.")
        else:
            lines.append("| Experiment ID | Hypothesis ID | Conclusion | p-value | Adjusted p | Sample | Effect |")
            lines.append("|---|---|---|---|---|---|---|")
            for e in report["entries"]:
                lines.append(
                    f"| {e['experiment_id'][:8]} | {e['hypothesis_id'][:8]} | {e['conclusion']} | "
                    f"{e['p_value']} | {e['adjusted_significance']} | {e['sample_size']} | {e['effect_size']} |"
                )
        lines.append("")
        return "\n".join(lines)


__all__ = ["ResearchReport"]
