"""Experiment schemas.

Each experiment is a reproducible statistical test of a hypothesis.  Results
include effect sizes, p-values, multiple-testing-adjusted measures, and
robustness outcomes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class ExperimentConclusion(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    REQUIRES_FURTHER_INVESTIGATION = "requires_further_investigation"


class Experiment(BaseModel):
    """A reproducible statistical experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: UUID = Field(default_factory=uuid4)
    hypothesis_id: UUID
    dataset_version: str = Field(..., description="Version of the dataset used")
    feature_configuration: dict[str, Any] = Field(
        default_factory=dict, description="Features and their parameters"
    )
    model_configuration: dict[str, Any] | None = Field(
        default=None, description="Model used, if any"
    )
    training_period: dict[str, Any] = Field(..., description="Start/end dates")
    validation_period: dict[str, Any] | None = Field(default=None)
    test_period: dict[str, Any] = Field(..., description="Out-of-sample period")
    statistical_methodology: str = Field(..., description="e.g. 'lagged OLS with HAC SEs'")
    sample_size: int | None = None
    effect_size: float | None = None
    p_value: float | None = None
    adjusted_significance: float | None = Field(
        default=None, description="Multiple-testing-corrected significance"
    )
    confidence_intervals: dict[str, Any] | None = None
    predictive_performance: dict[str, Any] | None = None
    robustness_results: dict[str, Any] | None = None
    reproducibility_metadata: dict[str, Any] = Field(
        default_factory=dict, description="seed, versions, code hash, environment"
    )
    conclusion: ExperimentConclusion = ExperimentConclusion.INCONCLUSIVE
    created_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ExperimentResult(BaseModel):
    """An individual metric produced by an experiment."""

    experiment_id: UUID
    metric_name: str
    metric_value: float
    metric_metadata: dict[str, Any] = Field(default_factory=dict)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


__all__ = ["Experiment", "ExperimentResult", "ExperimentConclusion"]
