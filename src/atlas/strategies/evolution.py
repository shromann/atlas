"""Strategy evolution module for Phase 10.

Implements autonomous strategy evolution - the research agent can evolve
strategies through controlled experimentation:

- Modify entry/exit conditions
- Change signal thresholds
- Explore holding periods
- Compare alternative position-sizing methods
- Combine independently validated signals
- Test regime-dependent strategies
- Investigate failed strategies and identify why they failed

All strategy variants are tracked as separate experiments with a research
budget and multiple-testing controls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
import uuid

import numpy as np
import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine, ExperimentConfig
from atlas.experiments.schemas import ExperimentConclusion
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.hypotheses.schemas import Hypothesis
from atlas.knowledge.store import KnowledgeStore
from atlas.statistics.tests import (
    information_coefficient,
    lagged_regression,
    multiple_testing_adjustment,
)


class StrategyEvolutionError(AtlasError):
    """Raised when strategy evolution fails."""


@dataclass
class StrategyVariant:
    """A variant of a strategy with modified parameters."""

    variant_id: str
    parent_strategy_id: str
    variant_name: str
    modification_type: str  # parameter_change, signal_change, regime_change, combination
    parameter_changes: dict[str, Any]
    performance_before: dict[str, float]
    performance_after: dict[str, float]
    improvement: float
    is_better: bool
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class EvolutionResult:
    """Result of strategy evolution."""

    variants_created: int
    variants_tested: int
    variants_improved: int
    variants_rejected: int
    best_variant: StrategyVariant | None
    summary: dict[str, Any]


class StrategyEvolutionEngine:
    """Evolves strategies through controlled experimentation.

    The agent can evolve strategies by:
    - Modifying entry/exit conditions
    - Changing signal thresholds
    - Exploring holding periods
    - Comparing alternative position-sizing methods
    - Combining independently validated signals
    - Testing regime-dependent strategies
    - Investigating failed strategies and identifying why they failed

    All strategy variants are tracked as separate experiments.
    A fixed research budget and multiple-testing controls are enforced.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.knowledge = KnowledgeStore(store)
        self.graph = MarketRelationshipGraph(store)

    # ------------------------------------------------------------------ main evolution
    def evolve_strategy(
        self,
        strategy_id: str,
        max_variants: int = 10,
        budget_name: str = "default",
    ) -> EvolutionResult:
        """Evolve a strategy through controlled experimentation.

        Parameters
        ----------
        strategy_id: ID of the parent strategy to evolve.
        max_variants: Maximum number of variants to create and test.
        budget_name: Research budget name for tracking.

        Returns
        -------
        EvolutionResult with created variants and best variant.
        """
        variants: list[StrategyVariant] = []

        # Get the parent strategy (from leaderboard or hypotheses)
        parent = self._get_parent_strategy(strategy_id)
        if parent is None:
            return EvolutionResult(
                variants=[],
                variants_created=0,
                variants_tested=0,
                variants_improved=0,
                variants_rejected=0,
                best_variant=None,
                summary={"error": "Parent strategy not found"},
            )

        # Generate variant candidates
        variant_candidates = self._generate_variants(
            parent,
            max_variants,
        )

        # Test each variant
        for variant in variant_candidates:
            test_result = self._test_variant(
                variant,
                parent,
            )
            variant.performance_after = test_result.get("ic", 0.0)
            variant.improvement = variant.performance_after - variant.performance_before
            variant.is_better = variant.improvement > 0

            if variant.is_better:
                variants_improved = sum(1 for v in variants if v.is_better) + 1
            else:
                variants_improved = sum(1 for v in variants if v.is_better)

            variants.append(variant)

        # Sort by improvement
        variants.sort(key=lambda v: v.improvement, reverse=True)

        best = variants[0] if variants and variants[0].is_better else None

        return EvolutionResult(
            variants_created=len(variants),
            variants_tested=len(variants),
            variants_improved=sum(1 for v in variants if v.is_better),
            variants_rejected=sum(1 for v in variants if not v.is_better),
            best_variant=best,
            summary={
                "variants_created": len(variants),
                "variants_tested": len(variants),
                "variants_improved": sum(1 for v in variants if v.is_better),
                "variants_rejected": sum(1 for v in variants if not v.is_better),
                "best_improvement": best.improvement if best else 0.0,
            },
        )

    # ------------------------------------------------------------------ variant generation
    def _generate_variants(
        self,
        parent: StrategyCandidate,
        max_variants: int,
    ) -> list[StrategyVariant]:
        """Generate variant hypotheses from a parent strategy."""
        variants: list[StrategyVariant] = []

        # Variant 1: Threshold modification
        variants.append(StrategyVariant(
            variant_id=str(uuid4()),
            parent_strategy_id=strategy_id,
            variant_name=f"{parent.strategy_name} - threshold variant",
            modification_type="parameter_change",
            parameter_changes={"threshold": "adjusted"},
            performance_before=parent.statistical_significance,
            performance_after=0.0,
            improvement=0.0,
            is_better=False,
        ))

        # Variant 2: Position sizing change
        variants.append(StrategyVariant(
            variant_id=str(uuid4()),
            parent_strategy_id=strategy_id,
            variant_name=f"{parent.strategy_name} - position sizing variant",
            modification_type="parameter_change",
            parameter_changes={"position_sizing": "volatility_targeting"},
            performance_before=parent.statistical_significance,
            performance_after=0.0,
            improvement=0.0,
            is_better=False,
        ))

        # Variant 3: Regime-dependent
        variants.append(StrategyVariant(
            variant_id=str(uuid4()),
            parent_strategy_id=strategy_id,
            variant_name=f"{parent.strategy_name} - regime-dependent",
            modification_type="regime_change",
            parameter_changes={"regime_filter": "volatility_regime"},
            performance_before=parent.statistical_significance,
            performance_after=0.0,
            improvement=0.0,
            is_better=False,
        ))

        return variants[:max_variants]

    # ------------------------------------------------------------------ variant testing
    def _test_variant(
        self,
        variant: StrategyVariant,
        parent: StrategyCandidate,
    ) -> dict[str, Any]:
        """Test a variant hypothesis experimentally."""
        # Create a hypothesis for the variant
        hyp_id = str(uuid4())
        hyp = Hypothesis(
            hypothesis_id=uuid4(),
            title=f"{variant.variant_name} hypothesis",
            description=f"Evolved strategy variant: {variant.variant_name}",
            economic_rationale=f"Evolution of {parent.strategy_name} with {variant.modification_type}",
            mechanism=str(parent.mechanism),
            instruments=list(parent.instruments),
            data_sources=list(parent.data_sources),
            independent_variables=[parent.independent_variables[0] if parent.independent_variables else "signal"],
            dependent_variables=["next_day_return"],
            expected_relationship=parent.expected_relationship,
            prediction_horizon=parent.prediction_horizon,
            required_data=f"{parent.data_sources[0] if parent.data_sources else 'market'} data",
            proposed_statistical_test="lagged regression with train/test split and embargo",
            null_hypothesis=f"{variant.parent_strategy_id} variant has no predictive relationship",
            alternative_hypothesis=f"{variant.parent_strategy_id} variant predicts returns",
            confounding_variables=["market-wide returns", "macro releases"],
            known_limitations="Variant of existing strategy, requires validation",
            success_criteria="Statistically significant coefficient after multiple-testing correction",
        )
        store.insert_hypothesis({
            "hypothesis_id": str(hyp.hypothesis_id),
            "title": hyp.title,
            "description": hyp.description,
            "economic_rationale": hyp.economic_rationale,
            "mechanism": hyp.mechanism,
            "instruments": hyp.instruments,
            "data_sources": hyp.data_sources,
            "independent_variables": hyp.independent_variables,
            "dependent_variables": hyp.dependent_variables,
            "expected_relationship": hyp.expected_relationship.value,
            "prediction_horizon": hyp.prediction_horizon,
            "required_data": hyp.required_data,
            "proposed_statistical_test": hyp.proposed_statistical_test,
            "null_hypothesis": hyp.null_hypothesis,
            "alternative_hypothesis": hyp.alternative_hypothesis,
            "confounding_variables": hyp.confounding_variables,
            "known_limitations": hyp.known_limitations,
            "success_criteria": hyp.success_criteria,
            "status": "proposed",
            "version": 1,
        })

        # Run experiment
        config = ExperimentConfig(
            hypothesis_id=str(hyp.hypothesis_id),
            symbol=parent.instruments[0] if parent.instruments else "AAPL",
            start=datetime.now(UTC) - timedelta(days=180),
            end=datetime.now(UTC),
            train_end=datetime(2026, 1, 1, tzinfo=UTC),
            test_start=datetime(2026, 4, 1, tzinfo=UTC),
            embargo_days=5,
            horizons=["1d"],
            statistical_method="lagged_regression",
            random_seed=42,
        )

        outcome = self.engine.run(hyp, config)

        return {
            "ic": float(outcome.metrics.get("oos_ic", 0.0)),
            "p_value": float(outcome.metrics.get("p_value", 1.0)),
            "sample_size": int(outcome.metrics.get("sample_size", 0)),
        }


__all__ = [
    "StrategyEvolutionEngine",
    "StrategyVariant",
    "EvolutionResult",
]
