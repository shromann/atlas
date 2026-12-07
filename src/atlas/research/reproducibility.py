"""Research reproducibility module for Phase 9.

Ensures every experiment is reproducible from its stored metadata by
persisting:

- Data version
- Data provider
- Data retrieval timestamp
- Feature configuration
- Model configuration
- Random seed
- Software version
- Statistical methodology
- Training/validation/test periods
- Experiment code version
- Results

Implements deterministic replay where feasible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine, ExperimentConfig


class ReproducibilityError(AtlasError):
    """Raised when reproducibility operations fail."""


@dataclass
class ReproducibilityResult:
    """Result of a reproducibility replay."""

    replay_id: str
    experiment_id: str
    replay_status: str  # pending / reproduced / failed / mismatched
    reproduced_ic: float | None
    reproduced_p_value: float | None
    match_within_tolerance: bool
    discrepancy_notes: str
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


class ReproducibilityEngine:
    """Ensures every experiment is reproducible from stored metadata."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)

    # ------------------------------------------------------------------ reproduce experiment
    def reproduce_experiment(
        self,
        experiment_id: str,
        tolerance: float = 0.01,
    ) -> ReproducibilityResult:
        """Reproduce a previous experiment from stored metadata.

        Parameters
        ----------
        experiment_id: ID of the original experiment to reproduce
        tolerance: tolerance for IC match (default 0.01 = 1%)

        Returns a ReproducibilityResult indicating whether the experiment
        could be reproduced deterministically.
        """
        from uuid import UUID

        exp = self.store.get_experiment(UUID(experiment_id))
        if exp is None:
            return ReproducibilityResult(
                replay_id=str(uuid4()),
                experiment_id=experiment_id,
                replay_status="failed",
                reproduced_ic=None,
                reproduced_p_value=None,
                match_within_tolerance=False,
                discrepancy_notes="experiment not found",
            )

        # Extract metadata for reproducibility
        hypothesis_id = str(exp["hypothesis_id"])
        dataset_version = str(exp.get("dataset_version", ""))
        feature_configuration = exp.get("feature_configuration", {}) or {}
        model_configuration = exp.get("model_configuration", {}) or {}
        training_period = exp.get("training_period", {}) or {}
        test_period = exp.get("test_period", {}) or {}
        statistical_methodology = str(exp.get("statistical_methodology", ""))
        reproducibility_metadata = exp.get("reproducibility_metadata", {}) or {}
        seed = reproducibility_metadata.get("random_seed", 42)

        # Get the hypothesis to know instruments
        hyp = self.store.get_hypothesis(UUID(hypothesis_id))
        if hyp is None:
            return ReproducibilityResult(
                replay_id=str(uuid4()),
                experiment_id=experiment_id,
                replay_status="failed",
                reproduced_ic=None,
                reproduced_p_value=None,
                match_within_tolerance=False,
                discrepancy_notes="hypothesis not found",
            )

        instruments = list(hyp.get("instruments") or [])
        if not instruments:
            return ReproducibilityResult(
                replay_id=str(uuid4()),
                experiment_id=experiment_id,
                replay_status="failed",
                reproduced_ic=None,
                reproduced_p_value=None,
                match_within_tolerance=False,
                discrepancy_notes="no instruments in hypothesis",
            )

        # Re-run the experiment with the same configuration and seed
        try:
            from atlas.experiments.engine import ExperimentationEngine
            eng = ExperimentationEngine(self.store)

            # Reconstruct hypothesis object
            from atlas.hypotheses.schemas import Hypothesis
            repro_hyp = Hypothesis(
                hypothesis_id=UUID(hypothesis_id),
                title=str(hyp.get("title", "")),
                description=str(hyp.get("description", "")),
                economic_rationale=str(hyp.get("economic_rationale", "")),
                mechanism=str(hyp.get("mechanism", "")),
                instruments=list(hyp.get("instruments") or []),
                data_sources=list(hyp.get("data_sources") or []),
                independent_variables=list(hyp.get("independent_variables") or []),
                dependent_variables=list(hyp.get("dependent_variables") or []),
                expected_relationship=str(hyp.get("expected_relationship", "undefined")),
                prediction_horizon=str(hyp.get("prediction_horizon", "1d")),
                required_data=str(hyp.get("required_data", "")),
                proposed_statistical_test=str(hyp.get("proposed_statistical_test", "")),
                null_hypothesis=str(hyp.get("null_hypothesis", "")),
                alternative_hypothesis=str(hyp.get("alternative_hypothesis", "")),
                confounding_variables=list(hyp.get("confounding_variables") or []),
                known_limitations=str(hyp.get("known_limitations", "")),
                success_criteria=str(hyp.get("success_criteria", "")),
            )

            # Build experiment config from stored metadata
            config = ExperimentConfig(
                hypothesis_id=hypothesis_id,
                symbol=instruments[0] if instruments else "",
                start=pd.to_datetime(training_period.get("start", "2025-01-01")),
                end=pd.to_datetime(test_period.get("end", "2026-01-01")),
                train_end=pd.to_datetime(training_period.get("end", "2025-07-01")),
                test_start=pd.to_datetime(test_period.get("start", "2025-07-01")),
                embargo_days=reproducibility_metadata.get("embargo_days", 5),
                horizons=list(hyp.get("prediction_horizon", "1d")),
                statistical_method=statistical_methodology,
                random_seed=int(seed),
                version=dataset_version,
            )

            outcome = eng.run(repro_hyp, config)

            # Compare results
            reproduced_ic = float(outcome.metrics.get("oos_ic", float("nan")))
            reproduced_p_value = float(outcome.metrics.get("p_value", float("nan")))

            # Get original metrics from experiment
            original_ic = float(exp.get("predictive_performance", {}).get("oos_ic", float("nan"))) if exp.get("predictive_performance") else float("nan")
            original_p = float(exp.get("p_value", float("nan")))

            # Check if within tolerance
            ic_match = abs(reproduced_ic - original_ic) < tolerance if np.isfinite(reproduced_ic) and np.isfinite(original_ic) else False
            p_match = abs(reproduced_p_value - original_p) < tolerance if np.isfinite(reproduced_p_value) and np.isfinite(original_p) else False
            match = ic_match and p_match

            status = "reproduced" if match else "mismatched"
            notes = (
                f"original_ic={original_ic:.4f}, reproduced_ic={reproduced_ic:.4f}, "
                f"original_p={original_p:.4f}, reproduced_p={reproduced_p_value:.4f}"
            )

            result = ReproducibilityResult(
                replay_id=str(uuid4()),
                experiment_id=experiment_id,
                replay_status=status,
                reproduced_ic=reproduced_ic,
                reproduced_p_value=reproduced_p_value,
                match_within_tolerance=bool(match),
                discrepancy_notes=notes,
            )
            self._persist_replay(result)
            return result

        except Exception as exc:  # noqa: BLE001
            return ReproducibilityResult(
                replay_id=str(uuid4()),
                experiment_id=experiment_id,
                replay_status="failed",
                reproduced_ic=None,
                reproduced_p_value=None,
                match_within_tolerance=False,
                discrepancy_notes=str(exc),
            )

    # ------------------------------------------------------------------ helpers
    def _persist_replay(self, result: ReproducibilityResult) -> None:
        try:
            self.store.insert_experiment_replay({
                "replay_id": result.replay_id,
                "experiment_id": result.experiment_id,
                "replay_status": result.replay_status,
                "reproduced_ic": result.reproduced_ic,
                "reproduced_p_value": result.reproduced_p_value,
                "match_within_tolerance": result.match_within_tolerance,
                "discrepancy_notes": result.discrepancy_notes,
            })
        except Exception:  # pragma: no cover - persistence is best effort
            pass

    # ------------------------------------------------------------------ reproducibility report
    def reproducibility_report(
        self,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        """Generate a reproducibility report for experiments."""

        df = self.store.list_experiment_replays(
            experiment_id=UUID(experiment_id) if experiment_id else None
        )

        if df.empty:
            return {
                "total_replays": 0,
                "reproduced": 0,
                "mismatched": 0,
                "failed": 0,
                "reproducibility_rate": 0.0,
                "entries": [],
            }

        entries = []
        for _, row in df.iterrows():
            entries.append({
                "replay_id": str(row["replay_id"]),
                "experiment_id": str(row["experiment_id"]),
                "replay_status": str(row.get("replay_status", "")),
                "reproduced_ic": float(row.get("reproduced_ic", float("nan"))),
                "reproduced_p_value": float(row.get("reproduced_p_value", float("nan"))),
                "match_within_tolerance": bool(row.get("match_within_tolerance", False)),
                "discrepancy_notes": str(row.get("discrepancy_notes", "")),
                "created_timestamp": str(row.get("created_timestamp", "")),
            })

        reproduced = sum(1 for e in entries if e["replay_status"] == "reproduced")
        mismatched = sum(1 for e in entries if e["replay_status"] == "mismatched")
        failed = sum(1 for e in entries if e["replay_status"] == "failed")

        return {
            "total_replays": len(entries),
            "reproduced": reproduced,
            "mismatched": mismatched,
            "failed": failed,
            "reproducibility_rate": float(reproduced / len(entries)) if entries else 0.0,
            "entries": entries,
        }


__all__ = [
    "ReproducibilityEngine",
    "ReproducibilityResult",
    "ReproducibilityError",
]
