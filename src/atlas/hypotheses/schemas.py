"""Structured hypothesis schemas.

Every hypothesis is stored in a structured, falsifiable format.  A hypothesis
is a proposed, testable relationship between alternative information and
subsequent financial market behaviour — never an established fact.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class HypothesisStatus(str, Enum):
    PROPOSED = "proposed"
    INVESTIGATING = "investigating"
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    REQUIRES_FURTHER_INVESTIGATION = "requires_further_investigation"
    SUPERSEDED = "superseded"


class ExpectedRelationship(str, Enum):
    POSITIVE = "positive"      # higher IV -> higher dependent variable
    NEGATIVE = "negative"      # higher IV -> lower dependent variable
    NONLINEAR = "nonlinear"
    UNDEFINED = "undefined"


class Hypothesis(BaseModel):
    """A single, falsifiable quantitative hypothesis."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: UUID = Field(default_factory=uuid4)
    title: str = Field(..., min_length=1, description="Short descriptive title")
    description: str = Field(..., description="Full description of the proposed relationship")
    economic_rationale: str = Field(..., description="Why the relationship might exist economically")
    mechanism: str = Field(..., description="Underlying causal or behavioural mechanism")
    instruments: list[str] = Field(default_factory=list, description="Relevant instrument symbols")
    data_sources: list[str] = Field(default_factory=list, description="Alternative data sources involved")
    independent_variables: list[str] = Field(
        default_factory=list, description="Predictor variables (alternative data)"
    )
    dependent_variables: list[str] = Field(
        default_factory=list, description="Target variables (returns, volatility, etc.)"
    )
    expected_relationship: ExpectedRelationship = ExpectedRelationship.UNDEFINED
    prediction_horizon: str = Field(..., description="e.g. '1d', '5d', '20d'")
    required_data: str = Field(..., description="Data needed to test the hypothesis")
    proposed_statistical_test: str = Field(..., description="e.g. 'lagged regression', 'Granger causality'")
    null_hypothesis: str = Field(..., description="H0: no relationship")
    alternative_hypothesis: str = Field(..., description="H1: a relationship exists")
    confounding_variables: list[str] = Field(
        default_factory=list, description="Variables that could explain the relationship spuriously"
    )
    known_limitations: str = Field(default="", description="Known limitations of the hypothesis")
    success_criteria: str = Field(..., description="What would count as supporting evidence")
    status: HypothesisStatus = HypothesisStatus.PROPOSED
    created_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: int = Field(default=1, ge=1)
    parent_hypothesis_id: UUID | None = Field(
        default=None, description="If this hypothesis revises an earlier one"
    )

    def mark(self, status: HypothesisStatus) -> None:
        self.status = status
        self.updated_timestamp = datetime.now(UTC)
        self.version += 1

    def is_falsifiable(self) -> bool:
        """A hypothesis is falsifiable if it specifies null/alternative and a test."""
        return bool(
            self.null_hypothesis.strip()
            and self.alternative_hypothesis.strip()
            and self.proposed_statistical_test.strip()
            and self.dependent_variables
        )


class HypothesisProposal(BaseModel):
    """Output of the hypothesis-generation agent: a proposed hypothesis plus
    the agent's reasoning for why it is worth investigating."""

    hypothesis: Hypothesis
    discovery_evidence: str = Field(
        default="", description="Observations that motivated this hypothesis"
    )
    priority: int = Field(default=5, ge=1, le=10, description="Investigation priority 1-10")
    related_experiment_ids: list[UUID] = Field(
        default_factory=list, description="Prior experiments this builds on or revises"
    )


__all__ = ["Hypothesis", "HypothesisProposal", "HypothesisStatus", "ExpectedRelationship"]
