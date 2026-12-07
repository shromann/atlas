"""Autonomous research agent orchestrator.

Manages the full hypothesis-testing loop:

1. Review available datasets.
2. Identify unexplored relationships.
3. Generate hypotheses (rule-based, with a clear extension point for an LLM).
4. Check whether similar hypotheses have already been tested (deduplication).
5. Design statistical experiments.
6. Invoke the experimentation engine.
7. Interpret results (deterministic statistics only).
8. Identify methodological weaknesses.
9. Generate follow-up hypotheses.
10. Record discoveries.
11. Update the research knowledge base.

All statistical computations are delegated to deterministic modules.  The
orchestrator coordinates and interprets; it never fabricates results.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from atlas.core.errors import ExperimentError
from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine, ExperimentConfig
from atlas.experiments.schemas import ExperimentConclusion
from atlas.hypotheses.schemas import Hypothesis, HypothesisStatus
from atlas.knowledge.store import KnowledgeStore


class ResearchOrchestrator:
    """Agentic research orchestrator (single-process agent)."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.knowledge = KnowledgeStore(store)
        self.engine = ExperimentationEngine(store)
        self._hypothesis_counter = 0

    # ------------------------------------------------------------------ loop
    def run_cycle(self, symbol: str, days: int = 180,
                  generate_new: bool = True) -> dict[str, Any]:
        """Execute one autonomous research cycle for a symbol.

        Returns a summary dict with hypothesis, experiment, and conclusion.
        """
        end = datetime.now(UTC)
        start = end - timedelta(days=days)

        report: dict[str, Any] = {
            "symbol": symbol,
            "window": {"start": start.date().isoformat(), "end": end.date().isoformat()},
            "hypothesis": None,
            "deduplication": [],
            "experiment": None,
            "follow_up": None,
        }

        # 1. Review existing research for this symbol.


        # 2. Generate a hypothesis (deduplicated against prior work).
        hypothesis: Hypothesis | None = None
        if generate_new:
            hypothesis = self._generate_hypothesis(symbol, start, end)
            if hypothesis is None:
                report["error"] = "could not generate a falsifiable hypothesis"
                return report

            # Check semantic similarity to avoid redundant experimentation.
            similar = self.knowledge.similar_hypotheses(
                f"{hypothesis.title} {hypothesis.description}", top_k=5, min_similarity=0.25
            )
            report["deduplication"] = [
                {"hypothesis_id": str(h["hypothesis_id"]), "title": h.get("title"),
                 "similarity": h.get("similarity")}
                for h in similar
            ]
            if any(h.get("similarity", 0) > 0.75 for h in similar):
                report["skipped_reason"] = "near-duplicate hypothesis already tested"
                report["hypothesis"] = hypothesis.model_dump()
                return report

        # 3. Persist hypothesis (initial insert).  Status changes below use a
        # direct UPDATE to avoid re-inserting a row that experiments reference.
        self.knowledge.save_hypothesis(hypothesis)
        hypothesis.mark(HypothesisStatus.INVESTIGATING)
        self.store.update_hypothesis_status(hypothesis.hypothesis_id, HypothesisStatus.INVESTIGATING.value)
        report["hypothesis"] = hypothesis.model_dump()

        # 4. Design + run experiment.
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
            self.store.update_hypothesis_status(hypothesis.hypothesis_id, HypothesisStatus.INCONCLUSIVE.value)
            report["error"] = str(exc)
            report["experiment"] = None
            return report

        # The engine already persists the experiment and its metrics.
        final_status = (HypothesisStatus.SUPPORTED if outcome.conclusion == ExperimentConclusion.SUPPORTED
                        else HypothesisStatus.REJECTED)
        self.store.update_hypothesis_status(hypothesis.hypothesis_id, final_status.value)

        report["experiment"] = {
            "experiment_id": outcome.experiment_id,
            "conclusion": outcome.conclusion.value,
            "metrics": outcome.metrics,
            "details": outcome.details,
        }

        # 5. Interpret + identify weaknesses.
        report["interpretation"] = self._interpret(outcome, hypothesis)
        report["weaknesses"] = self._identify_weaknesses(outcome)

        # 6. Follow-up hypothesis.
        follow_up = self._generate_follow_up(hypothesis, outcome)
        report["follow_up"] = follow_up

        return report

    # ------------------------------------------------------------------ hypothesis generation
    def _generate_hypothesis(self, symbol: str, start: datetime,
                             end: datetime) -> Hypothesis | None:
        """Generate a falsifiable hypothesis from the data actually available.

        Heuristic (offline, deterministic): explore whether alternative-data
        sentiment leads returns.  This is the extension point where an LLM
        would propose richer hypotheses.
        """
        self._hypothesis_counter += 1
        return Hypothesis(
            title=f"News sentiment leads next-day returns for {symbol}",
            description=(
                f"Days with strongly negative news sentiment about {symbol} are "
                "followed by negative next-day returns with elevated probability, "
                "and vice versa for positive sentiment."
            ),
            economic_rationale=(
                "Information diffusion: markets react to news with a short lag; "
                "negative sentiment increases the probability of selling pressure."
            ),
            mechanism=(
                "Publication of negative news -> reassessment of firm value -> "
                "downward price pressure over the next trading session."
            ),
            instruments=[symbol],
            data_sources=["news", "synthetic"],
            independent_variables=["news_sentiment"],
            dependent_variables=["next_day_return"],
            expected_relationship="negative",
            prediction_horizon="1d",
            required_data=(
                f"Daily news sentiment for {symbol} and daily OHLCV returns over "
                f"{start.date()} to {end.date()}."
            ),
            proposed_statistical_test="lagged regression of forward return on "
            "same-day sentiment, with chronological train/test split and embargo.",
            null_hypothesis=(
                "News sentiment has no predictive relationship with next-day "
                "returns (coefficient = 0)."
            ),
            alternative_hypothesis=(
                "News sentiment predicts next-day returns (coefficient != 0)."
            ),
            confounding_variables=[
                "Market-wide returns", "earnings announcements", "macro releases",
                "liquidity/volume shocks",
            ],
            known_limitations=(
                "Single instrument, single data source; synthetic data in "
                "offline mode does not validate tradability."
            ),
            success_criteria=(
                "Statistically significant coefficient after multiple-testing "
                "correction, with out-of-sample information coefficient > 0.05."
            ),
        )

    def _generate_follow_up(self, hypothesis: Hypothesis,
                            outcome: Any) -> dict[str, Any] | None:
        """Propose a follow-up hypothesis based on the result (deterministic)."""
        if outcome.conclusion == ExperimentConclusion.SUPPORTED:
            return {
                "title": "Refined: sentiment magnitude (not just sign) predicts returns",
                "rationale": "Supported hypothesis; test whether larger |sentiment| implies stronger moves.",
                "next_test": "regression of |return| on |sentiment|",
            }
        if outcome.conclusion == ExperimentConclusion.REJECTED:
            return {
                "title": "Alternative: sentiment leads volatility, not direction",
                "rationale": "Rejected directional hypothesis; test volatility prediction instead.",
                "next_test": "regression of realised volatility on sentiment",
            }
        return {
            "title": "Extend horizon",
            "rationale": "Inconclusive; test longer prediction horizons (5d, 20d).",
            "next_test": "lagged regression over 5d and 20d horizons",
        }

    # ------------------------------------------------------------------ interpretation
    def _interpret(self, outcome: Any, hypothesis: Hypothesis) -> dict[str, Any]:
        m = outcome.metrics
        sig = m.get("significant", 0) > 0.5
        return {
            "supported": bool(sig),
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
        if not m.get("sample_size") or m.get("sample_size", 0) < 50:
            weaknesses.append("Small sample size; result may not generalise.")
        if m.get("p_value") is not None and m.get("p_value", 1) > 0.01:
            weaknesses.append("Marginal significance; vulnerable to multiple-testing correction.")
        if m.get("oos_ic") is not None and abs(m.get("oos_ic", 0)) < 0.05:
            weaknesses.append("Weak out-of-sample information coefficient.")
        if m.get("significant", 0) <= 0.5:
            weaknesses.append("Not significant after multiple-testing correction.")
        if not weaknesses:
            weaknesses.append("No major weakness detected; treat as a candidate, not confirmed edge.")
        return weaknesses


__all__ = ["ResearchOrchestrator"]
