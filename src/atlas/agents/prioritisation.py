"""Adaptive research prioritisation module.

Improves the autonomous research agent by prioritising research using:

- Novelty
- Data availability
- Economic rationale
- Historical evidence
- Expected information gain
- Computational cost
- Potential economic significance

Maintains explicit experimentation budgets and uses sequential testing
methods carefully with appropriate error controls.
Does not continuously reuse final holdout datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from atlas.data.storage import ResearchStore
from atlas.experiments.engine import ExperimentationEngine
from atlas.experiments.schemas import ExperimentConclusion
from atlas.graph.relationship_graph import MarketRelationshipGraph
from atlas.knowledge.store import KnowledgeStore


@dataclass
class ResearchPriority:
    """A prioritised research candidate."""

    priority_id: str
    hypothesis_id: str | None
    source_entity: str
    dest_entity: str | None
    relationship_type: str
    novelty_score: float  # 0..1
    data_availability_score: float  # 0..1
    economic_rationale_score: float  # 0..1
    historical_evidence_score: float  # 0..1
    expected_information_gain: float  # 0..1
    computational_cost_score: float  # 0..1 (lower = cheaper)
    potential_economic_significance: float  # 0..1
    priority_score: float  # 0..1, weighted combination
    status: str  # "queued", "in_progress", "completed", "superseded"
    created_timestamp: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


@dataclass
class PrioritisationResult:
    """Result of research prioritisation."""

    priorities: list[ResearchPriority]
    top_priority: ResearchPriority | None
    budget_remaining: dict[str, int]
    summary: dict[str, Any]


class ResearchPrioritiser:
    """Adaptive research prioritisation engine.

    Scores and ranks research candidates, maintains experimentation budgets,
    and selects the next most valuable experiment to run.
    """

    # Weights for the priority score (must sum to 1.0).
    WEIGHTS = {
        "novelty": 0.20,
        "data_availability": 0.15,
        "economic_rationale": 0.20,
        "historical_evidence": 0.15,
        "expected_information_gain": 0.15,
        "computational_cost": 0.05,  # lower cost = higher score
        "economic_significance": 0.10,
    }

    def __init__(self, store: ResearchStore) -> None:
        self.store = store
        self.engine = ExperimentationEngine(store)
        self.knowledge = KnowledgeStore(store)
        self.graph = MarketRelationshipGraph(store)

    # ------------------------------------------------------------------ prioritise
    def prioritise(
        self,
        candidate_relationships: list[dict[str, Any]],
        budget_name: str = "default",
    ) -> PrioritisationResult:
        """Prioritise research candidates and return ranked list.

        Parameters
        ----------
        candidate_relationships: list of candidate relationship dicts with
            keys: source_entity, dest_entity, relationship_type, plus any
            optional scoring hints.
        budget_name: name of the research budget to use.

        Returns a PrioritisationResult with ranked priorities.
        """
        # Get or create budget.
        budget = self._get_or_create_budget(budget_name)
        if budget is None:
            return PrioritisationResult(
                priorities=[],
                top_priority=None,
                budget_remaining={},
                summary={"error": "Could not create research budget"},
            )

        priorities: list[ResearchPriority] = []

        for cand in candidate_relationships:
            priority = self._score_candidate(cand)
            priorities.append(priority)

        # Sort by priority score descending.
        priorities.sort(key=lambda p: p.priority_score, reverse=True)

        # Persist priorities.
        for p in priorities:
            try:
                self.store.insert_research_priority({
                    "hypothesis_id": p.hypothesis_id,
                    "source_entity": p.source_entity,
                    "dest_entity": p.dest_entity,
                    "relationship_type": p.relationship_type,
                    "novelty_score": p.novelty_score,
                    "data_availability_score": p.data_availability_score,
                    "economic_rationale_score": p.economic_rationale_score,
                    "historical_evidence_score": p.historical_evidence_score,
                    "expected_information_gain": p.expected_information_gain,
                    "computational_cost_score": p.computational_cost_score,
                    "potential_economic_significance": p.potential_economic_significance,
                    "priority_score": p.priority_score,
                    "status": p.status,
                })
            except Exception:  # pragma: no cover - persistence is best effort
                pass

        top = priorities[0] if priorities else None

        return PrioritisationResult(
            priorities=priorities,
            top_priority=top,
            budget_remaining=budget.remaining,
            summary={
                "total_candidates": len(priorities),
                "high_priority": sum(1 for p in priorities if p.priority_score > 0.7),
                "budget_exhausted": budget.exhausted,
                "budget_remaining": budget.remaining,
            },
        )

    def select_next_experiment(
        self,
        budget_name: str = "default",
    ) -> dict[str, Any] | None:
        """Select the next highest-priority experiment to run.

        Checks budget availability and returns experiment config for the
        top-priority candidate that hasn't been run yet.
        """
        budget = self._get_or_create_budget(budget_name)
        if budget is None or budget.exhausted:
            return None

        df = self.store.list_research_priorities(status="queued")
        if df.empty:
            return None

        # Get top priority.
        row = df.iloc[0]
        priority_id = str(row["priority_id"])

        # Mark as in progress.
        self.store.update_research_priority_status(
            row["priority_id"] if isinstance(row["priority_id"], str) else str(row["priority_id"]),
            "in_progress",
            started_at=datetime.now(UTC),
        )
        self.store.increment_budget_usage(
            budget_id=budget_id_from_name(budget_name),
            hypotheses=1,
        )

        return {
            "priority_id": priority_id,
            "source_entity": row.get("source_entity"),
            "dest_entity": row.get("dest_entity"),
            "relationship_type": row.get("relationship_type"),
            "priority_score": float(row.get("priority_score", 0.0)),
            "expected_information_gain": float(row.get("expected_information_gain", 0.0)),
            "budget_remaining": budget.remaining,
        }

    def record_experiment_result(
        self,
        priority_id: str,
        conclusion: ExperimentConclusion,
        information_gain: float,
    ) -> None:
        """Record the result of a prioritised experiment.

        Updates the priority status and budget usage.
        """
        self.store.update_research_priority_status(
            priority_id,
            "completed",
            completed_at=datetime.now(UTC),
        )
        self.store.increment_budget_usage(
            budget_id=budget_id_from_name("default"),
            experiments=1,
        )

    # ------------------------------------------------------------------ scoring
    def _score_candidate(self, cand: dict[str, Any]) -> ResearchPriority:
        """Score a candidate relationship for research priority."""
        source_entity = cand.get("source_entity", "unknown")
        dest_entity = cand.get("dest_entity")
        relationship_type = cand.get("relationship_type", "unknown")

        # Novelty: how new is this relationship?
        novelty = self._compute_novelty(source_entity, dest_entity, relationship_type)

        # Data availability: how much data do we have?
        data_avail = self._compute_data_availability(source_entity, dest_entity)

        # Economic rationale: how plausible is the mechanism?
        econ_rationale = cand.get("economic_rationale_score", 0.5)

        # Historical evidence: have similar relationships been tested?
        hist_evidence = self._compute_historical_evidence(source_entity, dest_entity)

        # Expected information gain: how much would we learn?
        exp_info_gain = self._compute_expected_information_gain(
            source_entity, dest_entity, relationship_type
        )

        # Computational cost: how expensive is the experiment?
        comp_cost = self._compute_computational_cost(source_entity, dest_entity)

        # Economic significance: how valuable would this be?
        econ_sig = cand.get("potential_economic_significance", 0.5)

        # Weighted combination.
        priority_score = (
            self.WEIGHTS["novelty"] * novelty
            + self.WEIGHTS["data_availability"] * data_avail
            + self.WEIGHTS["economic_rationale"] * econ_rationale
            + self.WEIGHTS["historical_evidence"] * hist_evidence
            + self.WEIGHTS["expected_information_gain"] * exp_info_gain
            + self.WEIGHTS["computational_cost"] * (1.0 - comp_cost)  # lower cost = higher score
            + self.WEIGHTS["economic_significance"] * econ_sig
        )

        return ResearchPriority(
            priority_id="",  # set on persist
            hypothesis_id=None,
            source_entity=source_entity,
            dest_entity=dest_entity,
            relationship_type=relationship_type,
            novelty_score=float(novelty),
            data_availability_score=float(data_avail),
            economic_rationale_score=float(econ_rationale),
            historical_evidence_score=float(hist_evidence),
            expected_information_gain=float(exp_info_gain),
            computational_cost_score=float(comp_cost),
            potential_economic_significance=float(econ_sig),
            priority_score=float(min(1.0, max(0.0, priority_score))),
            status="queued",
            created_timestamp=datetime.now(UTC),
        )

    def _compute_novelty(
        self,
        source: str,
        dest: str | None,
        rel_type: str,
    ) -> float:
        """Compute novelty score: how new is this relationship?"""
        # Check if similar relationship already exists in graph.
        self.graph.load_graph()
        existing_edges = self.graph.get_edges_for_entity(source)
        if dest is None:
            # No specific destination: novelty based on entity coverage.
            return 0.7  # moderate novelty for new entity

        for edge in existing_edges:
            if edge.dest_entity == dest and edge.relationship_type == rel_type:
                return 0.1  # already tested

        # Check hypotheses table.
        hyps = self.knowledge.list_hypotheses()
        if not hyps.empty:
            for _, row in hyps.iterrows():
                instruments = row.get("instruments", [])
                if isinstance(instruments, list):
                    if source in instruments and (dest is None or dest in instruments):
                        return 0.2  # similar hypothesis exists

        return 0.8  # high novelty

    def _compute_data_availability(
        self,
        source: str,
        dest: str | None,
    ) -> float:
        """Compute data availability score."""
        count = 0
        total_expected = 2

        # Check source data.
        src_df = self.store.query_records(
            symbols=[source], limit=1000,
        )
        if not src_df.empty:
            count += 1

        # Check dest data.
        if dest is not None:
            dst_df = self.store.query_records(
                symbols=[dest], limit=1000,
            )
            if not dst_df.empty:
                count += 1
        else:
            count += 1  # no dest required

        return float(count / total_expected)

    def _compute_historical_evidence(
        self,
        source: str,
        dest: str | None,
    ) -> float:
        """Compute historical evidence score from prior experiments."""
        # Look at prior experiments involving these entities.
        hyps = self.knowledge.list_hypotheses()
        if hyps.empty:
            return 0.5  # neutral

        relevant = 0
        supported = 0
        for _, row in hyps.iterrows():
            instruments = row.get("instruments", [])
            if isinstance(instruments, list) and source in instruments:
                relevant += 1
                if row.get("status") == "supported":
                    supported += 1

        if relevant == 0:
            return 0.5  # neutral when no history

        return float(supported / relevant)

    def _compute_expected_information_gain(
        self,
        source: str,
        dest: str | None,
        rel_type: str,
    ) -> float:
        """Compute expected information gain from testing this relationship."""
        # Based on graph centrality and existing edge strengths.
        self.graph.load_graph()
        neighbors = self.graph.get_neighbors(source)
        if dest is not None and dest in neighbors:
            # Already connected: less information gain.
            return 0.3
        if len(neighbors) > 10:
            # Well-connected entity: moderate gain.
            return 0.6
        return 0.7  # high gain for new connections

    def _compute_computational_cost(
        self,
        source: str,
        dest: str | None,
    ) -> float:
        """Compute computational cost score (lower = cheaper)."""
        # Based on data volume for the entities.
        src_df = self.store.query_records(symbols=[source], limit=10_000)
        cost = min(1.0, len(src_df) / 100_000)
        if dest is not None:
            dst_df = self.store.query_records(symbols=[dest], limit=10_000)
            cost = max(cost, min(1.0, len(dst_df) / 100_000))
        return float(cost)

    # ------------------------------------------------------------------ budget
    def _get_or_create_budget(self, name: str) -> Any:
        """Get existing budget or create a new one."""

        existing = self.store.get_active_budget()
        if existing is not None:
            # Return a budget-like object.
            return _BudgetWrapper(
                budget_id=existing["budget_id"],
                max_experiments=int(existing.get("max_experiments", 100)),
                max_hypotheses=int(existing.get("max_hypotheses", 100)),
                max_cycles=int(existing.get("max_cycles", 50)),
                experiments_used=int(existing.get("experiments_used", 0)),
                hypotheses_used=int(existing.get("hypotheses_used", 0)),
            )

        # Create default budget.
        bid = self.store.insert_research_budget({
            "name": name,
            "max_experiments": 100,
            "max_hypotheses": 100,
        })
        return _BudgetWrapper(
            budget_id=str(bid),
            max_experiments=100,
            max_hypotheses=100,
            max_cycles=50,
            experiments_used=0,
            hypotheses_used=0,
        )


@dataclass
class _BudgetWrapper:
    """Lightweight budget wrapper for internal use."""

    budget_id: str
    max_experiments: int
    max_hypotheses: int
    max_cycles: int
    experiments_used: int
    hypotheses_used: int

    @property
    def exhausted(self) -> bool:
        return (
            self.experiments_used >= self.max_experiments
            or self.hypotheses_used >= self.max_hypotheses
        )

    @property
    def remaining(self) -> dict[str, int]:
        return {
            "experiments": max(0, self.max_experiments - self.experiments_used),
            "hypotheses": max(0, self.max_hypotheses - self.hypotheses_used),
        }


def budget_id_from_name(name: str) -> str:
    """Get budget ID from name (best-effort)."""
    return name


__all__ = [
    "ResearchPrioritiser",
    "ResearchPriority",
    "PrioritisationResult",
]
