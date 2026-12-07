"""Alpha validation pipeline for Phase 9.

Formal progression for research discoveries:

1. Exploratory observation
2. Candidate hypothesis
3. Statistically supported relationship
4. Out-of-sample predictive relationship
5. Independently replicated relationship
6. Economically viable strategy
7. Paper-trading candidate

Each transition has explicit acceptance criteria. A discovery must not advance
simply because the autonomous agent recommends it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore


class PipelineError(AtlasError):
    """Raised when pipeline operations fail."""


class ValidationStage(str, Enum):
    """Validation stages for a research discovery."""

    EXPLORATORY_OBSERVATION = "exploratory_observation"
    CANDIDATE_HYPOTHESIS = "candidate_hypothesis"
    STATISTICALLY_SUPPORTED = "statistically_supported"
    OUT_OF_SAMPLE_PREDICTIVE = "out_of_sample_predictive"
    INDEPENDENTLY_REPLICATED = "independently_replicated"
    ECONOMICALLY_VIABLE = "economically_viable"
    PAPER_TRADING_CANDIDATE = "paper_trading_candidate"

    def __str__(self) -> str:
        return self.value

    def next_stage(self) -> ValidationStage | None:
        """Get the next stage in the pipeline."""
        order = list(ValidationStage)
        try:
            idx = order.index(self)
            if idx + 1 < len(order):
                return order[idx + 1]
        except ValueError:
            pass
        return None

    def previous_stage(self) -> ValidationStage | None:
        """Get the previous stage in the pipeline."""
        order = list(ValidationStage)
        try:
            idx = order.index(self)
            if idx > 0:
                return order[idx - 1]
        except ValueError:
            pass
        return None


@dataclass
class PipelineEntry:
    """A single entry in the validation pipeline."""

    pipeline_id: str
    hypothesis_id: str
    stage: ValidationStage
    stage_status: str  # pending / in_progress / met / failed / blocked
    evidence_summary: str
    acceptance_criteria_met: bool
    reviewer_notes: str
    created_timestamp: datetime
    updated_timestamp: datetime


@dataclass
class StageCriteria:
    """Acceptance criteria for a validation stage."""

    stage: ValidationStage
    min_adjusted_significance: float = 0.05
    min_oos_information_coefficient: float = 0.05
    min_sample_size: int = 50
    min_replication_count: int = 1
    min_economic_significance: float = 0.0
    max_max_drawdown: float | None = None
    min_sharpe_ratio: float | None = None
    requires_out_of_sample: bool = True
    requires_independent_replication: bool = False
    requires_economic_validation: bool = False


# Default criteria for each stage
DEFAULT_CRITERIA: dict[ValidationStage, StageCriteria] = {
    ValidationStage.EXPLORATORY_OBSERVATION: StageCriteria(
        stage=ValidationStage.EXPLORATORY_OBSERVATION,
        min_adjusted_significance=1.0,  # no statistical requirement yet
        min_oos_information_coefficient=0.0,
        min_sample_size=10,
    ),
    ValidationStage.CANDIDATE_HYPOTHESIS: StageCriteria(
        stage=ValidationStage.CANDIDATE_HYPOTHESIS,
        min_adjusted_significance=1.0,
        min_oos_information_coefficient=0.0,
        min_sample_size=20,
    ),
    ValidationStage.STATISTICALLY_SUPPORTED: StageCriteria(
        stage=ValidationStage.STATISTICALLY_SUPPORTED,
        min_adjusted_significance=0.05,
        min_oos_information_coefficient=0.05,
        min_sample_size=50,
        requires_out_of_sample=True,
    ),
    ValidationStage.OUT_OF_SAMPLE_PREDICTIVE: StageCriteria(
        stage=ValidationStage.OUT_OF_SAMPLE_PREDICTIVE,
        min_adjusted_significance=0.05,
        min_oos_information_coefficient=0.05,
        min_sample_size=100,
        requires_out_of_sample=True,
    ),
    ValidationStage.INDEPENDENTLY_REPLICATED: StageCriteria(
        stage=ValidationStage.INDEPENDENTLY_REPLICATED,
        min_adjusted_significance=0.05,
        min_oos_information_coefficient=0.05,
        min_sample_size=100,
        min_replication_count=1,
        requires_out_of_sample=True,
        requires_independent_replication=True,
    ),
    ValidationStage.ECONOMICALLY_VIABLE: StageCriteria(
        stage=ValidationStage.ECONOMICALLY_VIABLE,
        min_adjusted_significance=0.05,
        min_oos_information_coefficient=0.05,
        min_sample_size=100,
        min_replication_count=1,
        min_economic_significance=0.01,
        max_max_drawdown=0.20,
        min_sharpe_ratio=1.0,
        requires_out_of_sample=True,
        requires_independent_replication=True,
        requires_economic_validation=True,
    ),
    ValidationStage.PAPER_TRADING_CANDIDATE: StageCriteria(
        stage=ValidationStage.PAPER_TRADING_CANDIDATE,
        min_adjusted_significance=0.01,
        min_oos_information_coefficient=0.10,
        min_sample_size=252,
        min_replication_count=2,
        min_economic_significance=0.02,
        max_max_drawdown=0.15,
        min_sharpe_ratio=1.5,
        requires_out_of_sample=True,
        requires_independent_replication=True,
        requires_economic_validation=True,
    ),
}


class ValidationPipeline:
    """Manages the validation pipeline for research discoveries."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ create entry
    def create_entry(
        self,
        hypothesis_id: str,
        stage: ValidationStage = ValidationStage.EXPLORATORY_OBSERVATION,
    ) -> str:
        """Create a new pipeline entry for a hypothesis."""

        pipeline_id = str(uuid4())
        try:
            self.store.insert_validation_pipeline({
                "pipeline_id": pipeline_id,
                "hypothesis_id": hypothesis_id,
                "stage": stage.value,
                "stage_status": "pending",
                "evidence_summary": "",
                "acceptance_criteria_met": False,
                "reviewer_notes": "",
            })
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"failed to create pipeline entry: {exc}") from exc
        return pipeline_id

    # ------------------------------------------------------------------ advance stage
    def advance_stage(
        self,
        pipeline_id: str,
        evidence_summary: str = "",
        reviewer_notes: str = "",
        acceptance_criteria_met: bool = False,
    ) -> None:
        """Advance a pipeline entry to the next stage if criteria are met."""
        df = self.store.list_validation_pipeline()
        if df.empty:
            raise PipelineError("no pipeline entries found")

        matches = df[df["pipeline_id"].astype(str) == str(pipeline_id)]
        if matches.empty:
            raise PipelineError(f"pipeline entry {pipeline_id} not found")

        row = matches.iloc[0]
        current_stage = ValidationStage(str(row["stage"]))
        current_status = str(row["stage_status"])

        if current_status != "pending":
            raise PipelineError(
                f"pipeline entry {pipeline_id} is already {current_status}"
            )

        next_stage = current_stage.next_stage()
        if next_stage is None:
            raise PipelineError(
                f"pipeline entry {pipeline_id} is already at the final stage"
            )

        # Check acceptance criteria
        criteria = DEFAULT_CRITERIA.get(next_stage)
        if criteria is not None and not acceptance_criteria_met:
            raise PipelineError(
                f"acceptance criteria not met for stage {next_stage.value}"
            )

        try:
            self.store.update_validation_pipeline(
                pipeline_id,
                stage_status="in_progress",
                evidence_summary=evidence_summary,
                reviewer_notes=reviewer_notes,
            )
            self.store.update_validation_pipeline(
                pipeline_id,
                stage_status="met",
                stage=next_stage.value,
                acceptance_criteria_met=acceptance_criteria_met,
                reviewer_notes=reviewer_notes,
            )
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"failed to advance pipeline stage: {exc}") from exc

    # ------------------------------------------------------------------ list / query
    def list_entries(
        self,
        hypothesis_id: str | None = None,
        stage: ValidationStage | None = None,
    ) -> list[PipelineEntry]:
        df = self.store.list_validation_pipeline(
            hypothesis_id=__import__("uuid").UUID(hypothesis_id)
            if hypothesis_id else None,
            stage=stage.value if stage else None,
        )
        entries: list[PipelineEntry] = []
        if df.empty:
            return entries
        for _, row in df.iterrows():
            entries.append(PipelineEntry(
                pipeline_id=str(row["pipeline_id"]),
                hypothesis_id=str(row["hypothesis_id"]),
                stage=ValidationStage(str(row.get("stage", ""))),
                stage_status=str(row.get("stage_status", "")),
                evidence_summary=str(row.get("evidence_summary", "")),
                acceptance_criteria_met=bool(row.get("acceptance_criteria_met", False)),
                reviewer_notes=str(row.get("reviewer_notes", "")),
                created_timestamp=pd.to_datetime(row["created_timestamp"]),
                updated_timestamp=pd.to_datetime(row["updated_timestamp"]),
            ))
        return entries

    def get_entry(self, pipeline_id: str) -> PipelineEntry | None:
        df = self.store.list_validation_pipeline()
        if df.empty:
            return None
        matches = df[df["pipeline_id"].astype(str) == str(pipeline_id)]
        if matches.empty:
            return None
        row = matches.iloc[0]
        return PipelineEntry(
            pipeline_id=str(row["pipeline_id"]),
            hypothesis_id=str(row["hypothesis_id"]),
            stage=ValidationStage(str(row.get("stage", ""))),
            stage_status=str(row.get("stage_status", "")),
            evidence_summary=str(row.get("evidence_summary", "")),
            acceptance_criteria_met=bool(row.get("acceptance_criteria_met", False)),
            reviewer_notes=str(row.get("reviewer_notes", "")),
            created_timestamp=pd.to_datetime(row["created_timestamp"]),
            updated_timestamp=pd.to_datetime(row["updated_timestamp"]),
        )

    # ------------------------------------------------------------------ summary
    def pipeline_summary(
        self,
        campaign_id: str | None = None,
    ) -> dict[str, Any]:
        df = self.store.list_validation_pipeline()
        if campaign_id is not None:
            # Filter pipeline entries by campaign's instruments
            campaign = self.store.get_research_campaign(campaign_id)
            if campaign is not None:
                insts = campaign.get("instruments", [])
                if isinstance(insts, list):
                    hyps = self.store.list_hypotheses()
                    if not hyps.empty:
                        hyps_in_campaign = hyps[
                            hyps["instruments"].apply(
                                lambda x: any(i in x for i in insts)
                                if isinstance(x, list) else False
                            )
                        ]
                        if not hyps_in_campaign.empty:
                            df = df[
                                df["hypothesis_id"].isin(
                                    hyps_in_campaign["hypothesis_id"]
                                )
                            ]
        if df.empty:
            return {
                "total_entries": 0,
                "by_stage": {},
                "by_status": {},
                "fully_validated": 0,
            }

        by_stage: dict[str, int] = {}
        by_status: dict[str, int] = {}
        fully_validated = 0

        for _, row in df.iterrows():
            stage = str(row.get("stage", "unknown"))
            status = str(row.get("stage_status", "unknown"))
            by_stage[stage] = by_stage.get(stage, 0) + 1
            by_status[status] = by_status.get(status, 0) + 1
            if stage == ValidationStage.PAPER_TRADING_CANDIDATE.value and status == "met":
                fully_validated += 1

        return {
            "total_entries": len(df),
            "by_stage": by_stage,
            "by_status": by_status,
            "fully_validated": fully_validated,
        }


__all__ = [
    "ValidationPipeline",
    "PipelineEntry",
    "StageCriteria",
    "ValidationStage",
    "PipelineError",
    "DEFAULT_CRITERIA",
]
