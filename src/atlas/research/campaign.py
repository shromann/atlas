"""Research campaign system for Phase 9.

Provides structured research campaigns with explicit objectives, instruments,
data sources, budgets, and success criteria. Campaigns are reproducible and
independently identifiable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
import ast
import uuid

import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore


class CampaignError(AtlasError):
    """Raised when campaign operations fail."""


@dataclass
class ResearchCampaign:
    """A structured research campaign definition."""

    campaign_id: str
    name: str
    objective: str
    instruments: list[str]
    data_sources: list[str]
    historical_start: datetime
    historical_end: datetime
    prediction_horizons: list[str]
    candidate_features: list[str]
    hypothesis_budget: int
    statistical_budget: int
    validation_methodology: str
    success_criteria: str
    final_holdout_start: datetime | None = None
    final_holdout_end: datetime | None = None
    status: str = "draft"
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))

    def is_draft(self) -> bool:
        return self.status == "draft"

    def is_active(self) -> bool:
        return self.status == "active"

    def is_completed(self) -> bool:
        return self.status == "completed"


@dataclass
class CampaignExecution:
    """A single execution run of a research campaign."""

    execution_id: str
    campaign_id: str
    status: str
    hypotheses_generated: int
    experiments_run: int
    hypotheses_supported: int
    candidates_discovered: int
    candidates_replicated: int
    created_timestamp: datetime
    completed_timestamp: datetime | None = None


class ResearchCampaignManager:
    """Manages research campaigns: creation, execution tracking, and status."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ create
    def create_campaign(
        self,
        name: str,
        objective: str,
        instruments: list[str],
        data_sources: list[str],
        historical_start: datetime,
        historical_end: datetime,
        prediction_horizons: list[str] | None = None,
        candidate_features: list[str] | None = None,
        hypothesis_budget: int = 20,
        statistical_budget: int = 50,
        validation_methodology: str = "walk_forward",
        success_criteria: str = "",
        final_holdout_start: datetime | None = None,
        final_holdout_end: datetime | None = None,
    ) -> str:
        """Create a new research campaign and return its ID."""
        campaign_id = str(uuid.uuid4())
        campaign = ResearchCampaign(
            campaign_id=campaign_id,
            name=name,
            objective=objective,
            instruments=list(instruments),
            data_sources=list(data_sources),
            historical_start=historical_start,
            historical_end=historical_end,
            prediction_horizons=prediction_horizons or ["1d", "5d", "20d"],
            candidate_features=candidate_features or [],
            hypothesis_budget=hypothesis_budget,
            statistical_budget=statistical_budget,
            validation_methodology=validation_methodology,
            success_criteria=success_criteria,
            final_holdout_start=final_holdout_start,
            final_holdout_end=final_holdout_end,
        )
        try:
            self.store.insert_research_campaign({
                "campaign_id": campaign.campaign_id,
                "name": campaign.name,
                "objective": campaign.objective,
                "instruments": campaign.instruments,
                "data_sources": campaign.data_sources,
                "historical_start": campaign.historical_start,
                "historical_end": campaign.historical_end,
                "prediction_horizons": campaign.prediction_horizons,
                "candidate_features": campaign.candidate_features,
                "hypothesis_budget": campaign.hypothesis_budget,
                "statistical_budget": campaign.statistical_budget,
                "validation_methodology": campaign.validation_methodology,
                "success_criteria": campaign.success_criteria,
                "final_holdout_start": campaign.final_holdout_start,
                "final_holdout_end": campaign.final_holdout_end,
                "status": campaign.status,
            })
        except Exception as exc:  # noqa: BLE001
            raise CampaignError(f"failed to create campaign: {exc}") from exc
        return campaign_id

    # ------------------------------------------------------------------ list / query
    def list_campaigns(self, status: str | None = None) -> list[ResearchCampaign]:
        df = self.store.list_research_campaigns(status=status)
        campaigns: list[ResearchCampaign] = []
        if df.empty:
            return campaigns
        for _, row in df.iterrows():
            campaigns.append(ResearchCampaign(
                campaign_id=str(row["campaign_id"]),
                name=str(row.get("name", "")),
                objective=str(row.get("objective", "")),
                instruments=self._parse_list(row.get("instruments")),
                data_sources=self._parse_list(row.get("data_sources")),
                historical_start=pd.to_datetime(row["historical_start"]),
                historical_end=pd.to_datetime(row["historical_end"]),
                prediction_horizons=self._parse_list(row.get("prediction_horizons")),
                candidate_features=self._parse_list(row.get("candidate_features")),
                hypothesis_budget=int(row.get("hypothesis_budget", 0)),
                statistical_budget=int(row.get("statistical_budget", 0)),
                validation_methodology=str(row.get("validation_methodology", "")),
                success_criteria=str(row.get("success_criteria", "")),
                final_holdout_start=(
                    pd.to_datetime(row["final_holdout_start"])
                    if pd.notna(row.get("final_holdout_start"))
                    else None
                ),
                final_holdout_end=(
                    pd.to_datetime(row["final_holdout_end"])
                    if pd.notna(row.get("final_holdout_end"))
                    else None
                ),
                status=str(row.get("status", "draft")),
                created_timestamp=pd.to_datetime(row["created_timestamp"]),
                updated_timestamp=pd.to_datetime(row["updated_timestamp"]),
            ))
        return campaigns

    def get_campaign(self, campaign_id: str) -> ResearchCampaign | None:
        row = self.store.get_research_campaign(campaign_id)
        if row is None:
            return None
        return ResearchCampaign(
            campaign_id=str(row["campaign_id"]),
            name=str(row.get("name", "")),
            objective=str(row.get("objective", "")),
            instruments=self._parse_list(row.get("instruments")),
            data_sources=self._parse_list(row.get("data_sources")),
            historical_start=pd.to_datetime(row["historical_start"]),
            historical_end=pd.to_datetime(row["historical_end"]),
            prediction_horizons=self._parse_list(row.get("prediction_horizons")),
            candidate_features=self._parse_list(row.get("candidate_features")),
            hypothesis_budget=int(row.get("hypothesis_budget", 0)),
            statistical_budget=int(row.get("statistical_budget", 0)),
            validation_methodology=str(row.get("validation_methodology", "")),
            success_criteria=str(row.get("success_criteria", "")),
            final_holdout_start=(
                pd.to_datetime(row["final_holdout_start"])
                if pd.notna(row.get("final_holdout_start"))
                else None
            ),
            final_holdout_end=(
                pd.to_datetime(row["final_holdout_end"])
                if pd.notna(row.get("final_holdout_end"))
                else None
            ),
            status=str(row.get("status", "draft")),
            created_timestamp=pd.to_datetime(row["created_timestamp"]),
            updated_timestamp=pd.to_datetime(row["updated_timestamp"]),
        )

    @staticmethod
    def _parse_list(val: Any) -> list[str]:
        """Parse a list stored as a string in DuckDB VARCHAR column."""
        if val is None:
            return []
        if isinstance(val, list):
            return [str(v) for v in val]
        # DuckDB may return numpy arrays
        try:
            import numpy as np
            if isinstance(val, np.ndarray):
                return [str(v) for v in val.tolist()]
        except ImportError:
            pass
        if isinstance(val, str):
            try:
                parsed = ast.literal_eval(val)
                if isinstance(parsed, list):
                    return [str(v) for v in parsed]
            except (ValueError, SyntaxError):
                pass
            return [val]
        return [str(val)]

    def update_campaign_status(self, campaign_id: str, status: str) -> None:
        valid = {"draft", "active", "completed", "archived", "failed"}
        if status not in valid:
            raise CampaignError(f"invalid campaign status: {status}")
        self.store.update_campaign_status(campaign_id, status)

    # ------------------------------------------------------------------ execution
    def start_execution(self, campaign_id: str) -> str:
        """Start a campaign execution and return the execution ID."""
        campaign = self.get_campaign(campaign_id)
        if campaign is None:
            raise CampaignError(f"campaign {campaign_id} not found")
        if campaign.status not in ("draft", "active"):
            raise CampaignError(f"campaign {campaign_id} is not in draft or active status (current: {campaign.status})")
        # If already active, just return existing execution or create new one
        if campaign.status == "active":
            # Check if there's already a running execution
            existing = self.store.list_campaign_executions(campaign_id)
            if not existing.empty:
                return str(existing.iloc[0]["execution_id"])
        exec_id = str(uuid.uuid4())
        try:
            self.store.insert_campaign_execution({
                "execution_id": exec_id,
                "campaign_id": campaign_id,
                "status": "running",
                "hypotheses_generated": 0,
                "experiments_run": 0,
                "hypotheses_supported": 0,
                "candidates_discovered": 0,
                "candidates_replicated": 0,
            })
        except Exception as exc:  # noqa: BLE001
            raise CampaignError(f"failed to start campaign execution: {exc}") from exc
        return exec_id

    def update_execution(
        self,
        execution_id: str,
        status: str | None = None,
        hypotheses_generated: int | None = None,
        experiments_run: int | None = None,
        hypotheses_supported: int | None = None,
        candidates_discovered: int | None = None,
        candidates_replicated: int | None = None,
    ) -> None:
        try:
            self.store.update_campaign_execution(
                execution_id,
                status=status,
                hypotheses_generated=hypotheses_generated,
                experiments_run=experiments_run,
                hypotheses_supported=hypotheses_supported,
                candidates_discovered=candidates_discovered,
                candidates_replicated=candidates_replicated,
            )
        except Exception as exc:  # noqa: BLE001
            raise CampaignError(f"failed to update campaign execution: {exc}") from exc

    def list_executions(self, campaign_id: str | None = None) -> list[CampaignExecution]:
        df = self.store.list_campaign_executions(
            campaign_id=UUID(campaign_id) if campaign_id else None
        )
        executions: list[CampaignExecution] = []
        if df.empty:
            return executions
        for _, row in df.iterrows():
            executions.append(CampaignExecution(
                execution_id=str(row["execution_id"]),
                campaign_id=str(row["campaign_id"]),
                status=str(row.get("status", "")),
                hypotheses_generated=int(row.get("hypotheses_generated", 0)),
                experiments_run=int(row.get("experiments_run", 0)),
                hypotheses_supported=int(row.get("hypotheses_supported", 0)),
                candidates_discovered=int(row.get("candidates_discovered", 0)),
                candidates_replicated=int(row.get("candidates_replicated", 0)),
                created_timestamp=pd.to_datetime(row["created_timestamp"]),
                completed_timestamp=(
                    pd.to_datetime(row["completed_timestamp"])
                    if pd.notna(row.get("completed_timestamp"))
                    else None
                ),
            ))
        return executions


__all__ = [
    "ResearchCampaign",
    "CampaignExecution",
    "ResearchCampaignManager",
    "CampaignError",
]
