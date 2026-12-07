"""Autonomous hypothesis evolution agent.

Improves the research agent so it can:

1. Review existing research.
2. Identify unexplored relationships.
3. Generate hypotheses using available data.
4. Formalise statistical tests.
5. Execute experiments.
6. Interpret results.
7. Identify weaknesses.
8. Generate revised hypotheses.
9. Compare results against previous experiments.
10. Recommend further investigation.

Explicit research budgets and stopping conditions prevent uncontrolled
experimentation. The agent distinguishes between exploratory findings and
independently validated discoveries.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd

from atlas.core.errors import ExperimentError
from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine, ExperimentConfig
from atlas.experiments.schemas import ExperimentConclusion
from atlas.hypotheses.schemas import Hypothesis, HypothesisStatus
from atlas.knowledge.leaderboard import AlphaLeaderboard
from atlas.knowledge.store import KnowledgeStore


@dataclass
class ResearchBudget:
    """Explicit research budget to prevent uncontrolled experimentation."""

    max_experiments: int
    max_hypotheses: int
    max_cycles: int
    min_adjusted_significance: float = 0.05
    min_oos_ic: float = 0.05
    stop_after_n_consecutive_failures: int = 5
    experiments_used: int = 0
    hypotheses_used: int = 0
    cycles_used: int = 0
    consecutive_failures: int = 0

    @property
    def exhausted(self) -> bool:
        return (
            self.experiments_used >= self.max_experiments
            or self.hypotheses_used >= self.max_hypotheses
            or self.cycles_used >= self.max_cycles
            or self.consecutive_failures >= self.stop_after_n_consecutive_failures
        )

    @property
    def remaining(self) -> dict[str, int]:
        return {
            "experiments": max(0, self.max_experiments - self.experiments_used),
            "hypotheses": max(0, self.max_hypotheses - self.hypotheses_used),
            "cycles": max(0, self.max_cycles - self.cycles_used),
        }


@dataclass
class EvolutionCycleResult:
    """Result of one evolution cycle."""

    cycle: int
    hypothesis_id: str
    title: str
    conclusion: ExperimentConclusion
    metrics: dict[str, Any]
    weaknesses: list[str]
    follow_up: str | None
    budget_remaining: dict[str, int]
    is_validated: bool  # independently validated discovery vs exploratory


class HypothesisEvolutionAgent:
    """Iterative research agent that evolves hypotheses over multiple cycles.

    Unlike the basic orchestrator (single cycle), this agent:
    * Runs within an explicit research budget.
    * Compares each result against all previous experiments.
    * Generates revised hypotheses that address identified weaknesses.
    * Distinguishes exploratory findings from validated discoveries.
    * Stops when the budget is exhausted or stopping conditions are met.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.knowledge = KnowledgeStore(store)
        self.leaderboard = AlphaLeaderboard(store)
        self._cycle = 0

    # ------------------------------------------------------------------ main loop
    def evolve(
        self,
        symbol: str,
        days: int = 180,
        budget: ResearchBudget | None = None,
    ) -> dict[str, Any]:
        """Run iterative hypothesis evolution until budget exhaustion.

        Returns a serialisable summary of all cycles and final state.
        """
        budget = budget or ResearchBudget(
            max_experiments=20,
            max_hypotheses=20,
            max_cycles=10,
        )

        end = datetime.now(UTC)
        start = end - timedelta(days=days)

        cycle_results: list[EvolutionCycleResult] = []

        while not budget.exhausted:
            budget.cycles_used += 1
            self._cycle += 1
            cycle = self._cycle

            # Generate a hypothesis (deduplicated against prior work).
            hypothesis = self._generate_novel_hypothesis(symbol, start, end)
            if hypothesis is None:
                # No more novel hypotheses can be generated.
                break

            budget.hypotheses_used += 1

            # Check semantic similarity to avoid redundant experimentation.
            similar = self.knowledge.similar_hypotheses(
                f"{hypothesis.title} {hypothesis.description}",
                top_k=5,
                min_similarity=0.75,
            )
            if similar:
                # Near-duplicate already tested; skip and count as a failure.
                budget.consecutive_failures += 1
                if budget.exhausted:
                    break
                continue

            # Persist hypothesis.
            self.knowledge.save_hypothesis(hypothesis)
            hypothesis.mark(HypothesisStatus.INVESTIGATING)
            self.store.update_hypothesis_status(
                hypothesis.hypothesis_id, HypothesisStatus.INVESTIGATING.value
            )

            # Design + run experiment.
            config = ExperimentConfig(
                hypothesis_id=str(hypothesis.hypothesis_id),
                symbol=symbol,
                start=start,
                end=end,
                train_end=start + timedelta(days=int(days * 0.6)),
                test_start=start + timedelta(days=int(days * 0.7)),
                embargo_days=5,
                horizons=["1d"],
                statistical_method="lagged_regression",
                random_seed=42,
            )
            try:
                outcome = self.engine.run(hypothesis, config)
            except ExperimentError as exc:
                self.store.update_hypothesis_status(
                    hypothesis.hypothesis_id, HypothesisStatus.INCONCLUSIVE.value
                )
                budget.experiments_used += 1
                budget.consecutive_failures += 1
                cycle_results.append(EvolutionCycleResult(
                    cycle=cycle,
                    hypothesis_id=str(hypothesis.hypothesis_id),
                    title=hypothesis.title,
                    conclusion=ExperimentConclusion.INCONCLUSIVE,
                    metrics={"error": str(exc)},
                    weaknesses=["Experiment could not be executed"],
                    follow_up=None,
                    budget_remaining=budget.remaining,
                    is_validated=False,
                ))
                if budget.exhausted:
                    break
                continue

            budget.experiments_used += 1
            budget.consecutive_failures = 0  # reset on successful experiment

            weaknesses = self._identify_weaknesses(outcome)

            # Compare against previous experiments.
            prior = self.knowledge.list_experiments(str(hypothesis.hypothesis_id))
            comparison = self._compare_against_priors(outcome, prior)

            # Determine if this is an independently validated discovery.
            is_validated = self._is_validated_discovery(outcome)

            # Persist experiment result to leaderboard if promising.
            if is_validated:
                self.leaderboard.add_entry(
                    hypothesis_id=str(hypothesis.hypothesis_id),
                    title=hypothesis.title,
                    instruments=hypothesis.instruments,
                    data_sources=hypothesis.data_sources,
                    prediction_horizon=hypothesis.prediction_horizon,
                    sample_size=int(outcome.metrics.get("sample_size", 0)),
                    effect_size=outcome.metrics.get("effect_size"),
                    adjusted_significance=outcome.metrics.get("adjusted_p_value"),
                    oos_information_coefficient=outcome.metrics.get("oos_ic"),
                    predictive_stability=comparison.get("stability"),
                    regime_sensitivity=None,
                    net_sharpe_ratio=None,
                    max_drawdown=None,
                    transaction_cost_bps=None,
                    replication_status="pending",
                )

            # Update hypothesis status.
            final_status = (
                HypothesisStatus.SUPPORTED
                if outcome.conclusion == ExperimentConclusion.SUPPORTED
                else HypothesisStatus.REJECTED
            )
            self.store.update_hypothesis_status(
                hypothesis.hypothesis_id, final_status.value
            )

            # Generate revised hypothesis addressing weaknesses.
            follow_up = self._generate_revised_hypothesis(hypothesis, outcome, weaknesses)

            cycle_results.append(EvolutionCycleResult(
                cycle=cycle,
                hypothesis_id=str(hypothesis.hypothesis_id),
                title=hypothesis.title,
                conclusion=outcome.conclusion,
                metrics=outcome.metrics,
                weaknesses=weaknesses,
                follow_up=follow_up,
                budget_remaining=budget.remaining,
                is_validated=is_validated,
            ))

            if budget.exhausted:
                break

        return {
            "symbol": symbol,
            "window": {"start": start.date().isoformat(), "end": end.date().isoformat()},
            "budget": {
                "max_experiments": budget.max_experiments,
                "max_hypotheses": budget.max_hypotheses,
                "max_cycles": budget.max_cycles,
                "experiments_used": budget.experiments_used,
                "hypotheses_used": budget.hypotheses_used,
                "cycles_used": budget.cycles_used,
                "remaining": budget.remaining,
                "exhausted": budget.exhausted,
            },
            "cycles": [
                {
                    "cycle": r.cycle,
                    "hypothesis_id": r.hypothesis_id,
                    "title": r.title,
                    "conclusion": r.conclusion.value,
                    "metrics": r.metrics,
                    "weaknesses": r.weaknesses,
                    "follow_up": r.follow_up,
                    "is_validated": r.is_validated,
                }
                for r in cycle_results
            ],
            "validated_discoveries": [
                r for r in cycle_results if r.is_validated
            ],
            "exploratory_findings": [
                r for r in cycle_results if not r.is_validated
            ],
        }

    # ------------------------------------------------------------------ novel hypothesis generation
    def _generate_novel_hypothesis(
        self, symbol: str, start: datetime, end: datetime
    ) -> Hypothesis | None:
        """Generate a novel hypothesis, avoiding near-duplicates of prior work.

        This is a deterministic heuristic; an LLM would propose richer
        cross-source hypotheses here.
        """
        self.engine.experiment_count  # touch to ensure engine is initialised

        # Cycle through different relationship types to avoid repetition.
        cycle = self._cycle
        relationship_types = [
            ("sentiment", "next_day_return", "negative",
             "Negative news sentiment predicts next-day downside"),
            ("volume", "volatility", "positive",
             "Unusual trading volume predicts increased volatility"),
            ("momentum", "return", "positive",
             "Positive price momentum predicts continued upward movement"),
        ]
        rel_type = relationship_types[cycle % len(relationship_types)]
        ind_var, dep_var, expected, title_suffix = rel_type

        return Hypothesis(
            title=f"{title_suffix} for {symbol} (cycle {cycle})",
            description=(
                f"{title_suffix} over the prediction horizon, based on "
                f"{ind_var} as the predictor."
            ),
            economic_rationale=(
                "Information diffusion and market microstructure suggest "
                "alternative data leads price movement with a short lag."
            ),
            mechanism=(
                f"Publication of {ind_var} information -> market reassessment -> "
                f"price movement over {hypothesis_horizon(cycle)}."
            ),
            instruments=[symbol],
            data_sources=["news", "synthetic"],
            independent_variables=[ind_var],
            dependent_variables=[dep_var],
            expected_relationship=expected,
            prediction_horizon=hypothesis_horizon(cycle),
            required_data=(
                f"{ind_var} and {dep_var} data for {symbol} over "
                f"{start.date()} to {end.date()}."
            ),
            proposed_statistical_test=(
                "lagged regression of forward return on predictor, "
                "chronological train/test split with embargo."
            ),
            null_hypothesis=f"{ind_var} has no predictive relationship with {dep_var}.",
            alternative_hypothesis=f"{ind_var} predicts {dep_var} (coefficient != 0).",
            confounding_variables=[
                "Market-wide returns", "earnings announcements",
                "macro releases", "liquidity shocks",
            ],
            known_limitations=(
                "Single instrument; requires cross-source and regime validation."
            ),
            success_criteria=(
                "Statistically significant coefficient after multiple-testing "
                "correction with out-of-sample IC > 0.05."
            ),
        )

    # ------------------------------------------------------------------ interpretation / comparison
    def _interpret(self, outcome: Any, hypothesis: Hypothesis) -> dict[str, Any]:
        m = outcome.metrics
        return {
            "supported": outcome.conclusion == ExperimentConclusion.SUPPORTED,
            "coefficient": m.get("coef"),
            "p_value": m.get("p_value"),
            "adjusted_p_value": m.get("adjusted_p_value"),
            "out_of_sample_ic": m.get("oos_ic"),
            "sample_size": m.get("sample_size"),
            "verdict": outcome.conclusion.value,
        }

    def _identify_weaknesses(self, outcome: Any) -> list[str]:
        weaknesses: list[str] = []
        m = outcome.metrics
        sample = m.get("sample_size", 0) or 0
        if sample < 50:
            weaknesses.append("Small sample size; result may not generalise.")
        p = m.get("p_value")
        if p is not None and p > 0.01:
            weaknesses.append("Marginal significance; vulnerable to multiple-testing correction.")
        oos = m.get("oos_ic")
        if oos is not None and abs(oos) < 0.05:
            weaknesses.append("Weak out-of-sample information coefficient.")
        if m.get("significant", 0) <= 0.5:
            weaknesses.append("Not significant after multiple-testing correction.")
        if not weaknesses:
            weaknesses.append(
                "No major weakness detected; treat as a candidate, not confirmed edge."
            )
        return weaknesses

    def _compare_against_priors(
        self, outcome: Any, prior: Any
    ) -> dict[str, Any]:
        """Compare current experiment against prior experiments for the same hypothesis."""
        if prior is None or getattr(prior, "empty", True):
            return {"n_priors": 0, "stability": None, "consistent": None}
        n_priors = len(prior)
        # Check if conclusions are consistent across priors.
        conclusions = [str(c) for c in prior.get("conclusion", []) if pd.notna(c)]
        consistent = (
            all(c == outcome.conclusion.value for c in conclusions)
            if conclusions
            else None
        )
        return {
            "n_priors": n_priors,
            "stability": 1.0 if consistent else (0.0 if consistent is False else None),
            "consistent": consistent,
        }

    def _is_validated_discovery(self, outcome: Any) -> bool:
        """True if this is an independently validated discovery (not just exploratory)."""
        m = outcome.metrics
        adjusted = m.get("adjusted_p_value")
        oos_ic = m.get("oos_ic")
        sample = m.get("sample_size", 0) or 0
        return bool(
            adjusted is not None
            and adjusted < 0.05
            and oos_ic is not None
            and abs(oos_ic) > 0.05
            and sample >= 50
        )

    def _generate_revised_hypothesis(
        self, hypothesis: Hypothesis, outcome: Any, weaknesses: list[str]
    ) -> str | None:
        """Generate a revised hypothesis addressing identified weaknesses."""
        m = outcome.metrics
        if outcome.conclusion == ExperimentConclusion.SUPPORTED:
            return (
                f"Refined: test whether |{hypothesis.independent_variables[0] if hypothesis.independent_variables else 'signal'}| "
                f"magnitude predicts |{hypothesis.dependent_variables[0] if hypothesis.dependent_variables else 'target'}|."
            )
        if outcome.conclusion == ExperimentConclusion.REJECTED:
            return (
                f"Alternative: test whether {hypothesis.independent_variables[0] if hypothesis.independent_variables else 'signal'} "
                f"predicts volatility rather than direction."
            )
        if m.get("oos_ic") is not None and abs(m.get("oos_ic", 0)) < 0.05:
            return "Extend prediction horizon to 5d or 20d to capture delayed diffusion."
        return None


def hypothesis_horizon(cycle: int) -> str:
    """Cycle through prediction horizons."""
    return ["1d", "5d", "20d"][cycle % 3]


__all__ = [
    "HypothesisEvolutionAgent",
    "ResearchBudget",
    "EvolutionCycleResult",
    "hypothesis_horizon",
]
