"""Alpha leaderboard for candidate predictive relationships.

Tracks discovered predictive relationships with their statistical and
economic properties, separating them from executable trading strategies.

The leaderboard is a persistent record — entries are never deleted, only
updated as new evidence arrives. Replication status tracks whether a
finding has been independently verified on unseen data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from atlas.data.storage import ResearchStore


@dataclass
class LeaderboardEntry:
    """A single candidate predictive relationship on the alpha leaderboard."""

    entry_id: str
    hypothesis_id: str
    title: str
    instruments: list[str]
    data_sources: list[str]
    prediction_horizon: str
    sample_size: int
    effect_size: float | None = None
    adjusted_significance: float | None = None
    oos_information_coefficient: float | None = None
    predictive_stability: float | None = None
    regime_sensitivity: float | None = None
    net_sharpe_ratio: float | None = None
    max_drawdown: float | None = None
    transaction_cost_bps: float | None = None
    replication_status: str = "pending"
    discovery_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_validated: datetime | None = None

    @property
    def is_promising(self) -> bool:
        """True if the entry meets preliminary alpha criteria."""
        if self.adjusted_significance is None or self.adjusted_significance >= 0.05:
            return False
        if self.oos_information_coefficient is None or abs(self.oos_information_coefficient) < 0.05:
            return False
        return True

    @property
    def is_replicated(self) -> bool:
        return self.replication_status == "replicated"


class AlphaLeaderboard:
    """Persistent leaderboard of candidate predictive relationships."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ add entry
    def add_entry(
        self,
        hypothesis_id: str,
        title: str,
        instruments: list[str],
        data_sources: list[str],
        prediction_horizon: str,
        sample_size: int,
        effect_size: float | None = None,
        adjusted_significance: float | None = None,
        oos_information_coefficient: float | None = None,
        predictive_stability: float | None = None,
        regime_sensitivity: float | None = None,
        net_sharpe_ratio: float | None = None,
        max_drawdown: float | None = None,
        transaction_cost_bps: float | None = None,
        replication_status: str = "pending",
    ) -> str:
        """Add a new candidate relationship to the leaderboard.

        Returns the entry ID.
        """
        entry_id = self.store.insert_leaderboard_entry({
            "hypothesis_id": hypothesis_id,
            "title": title,
            "instruments": instruments,
            "data_sources": data_sources,
            "prediction_horizon": prediction_horizon,
            "sample_size": sample_size,
            "effect_size": effect_size,
            "adjusted_significance": adjusted_significance,
            "oos_information_coefficient": oos_information_coefficient,
            "predictive_stability": predictive_stability,
            "regime_sensitivity": regime_sensitivity,
            "net_sharpe_ratio": net_sharpe_ratio,
            "max_drawdown": max_drawdown,
            "transaction_cost_bps": transaction_cost_bps,
            "replication_status": replication_status,
        })
        return str(entry_id)

    # ------------------------------------------------------------------ list / query
    def list_entries(
        self, promising_only: bool = False, replicated_only: bool = False
    ) -> list[LeaderboardEntry]:
        """List leaderboard entries, optionally filtered.

        Ordered by out-of-sample information coefficient magnitude.
        """
        df = self.store.list_leaderboard()
        if df.empty:
            return []

        entries: list[LeaderboardEntry] = []
        for _, row in df.iterrows():
            entry = self._row_to_entry(row)
            if promising_only and not entry.is_promising:
                continue
            if replicated_only and not entry.is_replicated:
                continue
            entries.append(entry)

        entries.sort(key=lambda e: abs(e.oos_information_coefficient or 0), reverse=True)
        return entries

    def get_entry(self, entry_id: str) -> LeaderboardEntry | None:
        df = self.store.list_leaderboard()
        if df.empty:
            return None
        matches = df[df["entry_id"].astype(str) == str(entry_id)]
        if matches.empty:
            return None
        return self._row_to_entry(matches.iloc[0])

    def get_entry_by_hypothesis(self, hypothesis_id: str) -> LeaderboardEntry | None:

        df = self.store.list_leaderboard()
        if df.empty:
            return None
        # Compare as strings to handle DuckDB UUID type differences.
        matches = df[df["hypothesis_id"].astype(str) == str(hypothesis_id)]
        if matches.empty:
            return None
        return self._row_to_entry(matches.iloc[0])

    # ------------------------------------------------------------------ update / replicate
    def update_replication(
        self,
        entry_id: str,
        status: str,
        validated_at: datetime | None = None,
    ) -> None:
        """Update the replication status of an entry.

        status: 'pending' | 'replicated' | 'failed' | 'inconclusive'
        """
        from uuid import UUID

        self.store.update_leaderboard_replication(
            UUID(entry_id), status, validated_at
        )

    def update_metrics(
        self,
        entry_id: str,
        **metrics: Any,
    ) -> None:
        """Update statistical/economic metrics for an entry via raw SQL."""
        from uuid import UUID

        if not metrics:
            return
        sets = ", ".join(f"{k} = ?" for k in metrics)
        values = list(metrics.values()) + [str(UUID(entry_id))]
        self.store.execute(
            f"UPDATE alpha_leaderboard SET {sets} WHERE entry_id = ?",
            values,
        )

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict[str, Any]:
        entries = self.list_entries()
        promising = [e for e in entries if e.is_promising]
        replicated = [e for e in entries if e.is_replicated]
        failed = [e for e in entries if e.replication_status == "failed"]

        return {
            "total_entries": len(entries),
            "promising": len(promising),
            "replicated": len(replicated),
            "failed_replication": len(failed),
            "pending_replication": len(
                [e for e in entries if e.replication_status == "pending"]
            ),
            "top_entry": {
                "title": entries[0].title,
                "oos_ic": entries[0].oos_information_coefficient,
                "adjusted_significance": entries[0].adjusted_significance,
            } if entries else None,
        }

    @staticmethod
    def _row_to_entry(row: Any) -> LeaderboardEntry:
        def _as_list(val: Any) -> list[str]:
            if val is None:
                return []
            import numpy as np

            if isinstance(val, np.ndarray):
                return [str(v) for v in val.tolist()]
            if isinstance(val, (list, tuple)):
                return [str(v) for v in val]
            return [str(val)]

        return LeaderboardEntry(
            entry_id=str(row["entry_id"]),
            hypothesis_id=str(row["hypothesis_id"]),
            title=str(row.get("title", "")),
            instruments=_as_list(row.get("instruments")),
            data_sources=_as_list(row.get("data_sources")),
            prediction_horizon=str(row.get("prediction_horizon", "")),
            sample_size=int(row.get("sample_size", 0)),
            effect_size=row.get("effect_size"),
            adjusted_significance=row.get("adjusted_significance"),
            oos_information_coefficient=row.get("oos_information_coefficient"),
            predictive_stability=row.get("predictive_stability"),
            regime_sensitivity=row.get("regime_sensitivity"),
            net_sharpe_ratio=row.get("net_sharpe_ratio"),
            max_drawdown=row.get("max_drawdown"),
            transaction_cost_bps=row.get("transaction_cost_bps"),
            replication_status=str(row.get("replication_status", "pending")),
            discovery_timestamp=pd.to_datetime(row["discovery_timestamp"]),
            last_validated=(
                pd.to_datetime(row["last_validated"])
                if pd.notna(row.get("last_validated"))
                else None
            ),
        )


__all__ = [
    "AlphaLeaderboard",
    "LeaderboardEntry",
]
