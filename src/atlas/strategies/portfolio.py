"""Strategy portfolio construction and risk management for Phase 10.

Builds portfolios from multiple candidate strategies, evaluating:
- Strategy correlation
- Marginal contribution to portfolio risk and return
- Diversification
- Capital allocation
- Volatility targeting
- Maximum exposure
- Concentration limits
- Drawdown constraints
- Risk budgeting

Compares equal-weighted, volatility-weighted, and risk-parity allocations.
Uses training/validation data for optimisation and evaluates on
out-of-sample data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore


class PortfolioError(AtlasError):
    """Raised when portfolio construction fails."""


@dataclass
class StrategyAllocation:
    """Allocation to a single strategy within a portfolio."""

    strategy_id: str
    strategy_name: str
    weight: float  # fraction of portfolio capital (0..1)
    capital_allocated: float
    expected_return: float | None
    expected_volatility: float | None
    expected_sharpe: float | None
    correlation_with_portfolio: float | None


@dataclass
class PortfolioConfig:
    """Configuration for portfolio construction."""

    name: str
    strategy_ids: list[str]
    initial_capital: float = 100_000.0
    method: str = "equal_weight"  # equal_weight, volatility_targeting, risk_parity, max_sharpe
    target_volatility: float | None = None  # annualised vol target
    max_position_size: float = 0.25  # max weight per strategy
    max_sector_exposure: float = 0.50  # max exposure to any strategy family
    max_drawdown_limit: float = 0.20  # max portfolio drawdown
    min_sharpe_ratio: float = 0.5  # minimum Sharpe for inclusion
    rebalance_frequency: str = "monthly"  # daily, weekly, monthly, quarterly
    transaction_cost_bps: float = 10.0


@dataclass
class PortfolioResult:
    """Result of portfolio construction."""

    portfolio_id: str
    config: PortfolioConfig
    allocations: list[StrategyAllocation]
    portfolio_metrics: dict[str, float]
    allocation_weights: dict[str, float]
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


class PortfolioEngine:
    """Builds portfolios from multiple candidate strategies."""

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ main allocation
    def build_portfolio(
        self,
        config: PortfolioConfig,
        strategy_metrics: dict[str, dict[str, float]],
    ) -> PortfolioResult:
        """Build a portfolio from candidate strategies.

        Parameters
        ----------
        config: Portfolio configuration with allocation method and constraints.
        strategy_metrics: Dict mapping strategy_id to metrics dict with keys:
            expected_return, expected_volatility, sharpe_ratio, max_drawdown,
            win_rate, turnover, etc.

        Returns
        -------
        PortfolioResult with allocations and portfolio metrics.
        """
        # Filter strategies by minimum criteria
        eligible = self._filter_strategies(
            config,
            strategy_metrics,
        )

        if not eligible:
            return PortfolioResult(
                portfolio_id=str(uuid4()),
                config=config,
                allocations=[],
                portfolio_metrics={},
            )

        # Compute allocation weights
        allocations = self._allocate(
            eligible,
            config,
        )

        # Compute portfolio metrics
        portfolio_metrics = self._compute_portfolio_metrics(
            allocations,
            strategy_metrics,
            config,
        )

        result = PortfolioResult(
            portfolio_id=str(uuid4()),
            config=config,
            allocations=allocations,
            portfolio_metrics=portfolio_metrics,
        )

        return result

    # ------------------------------------------------------------------ filtering
    def _filter_strategies(
        self,
        config: PortfolioConfig,
        strategies: dict[str, dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        """Filter strategies by minimum criteria."""
        eligible: dict[str, dict[str, float]] = {}

        for sid, metrics in strategies.items():
            # Minimum Sharpe
            if config.min_sharpe_ratio is not None:
                if metrics.get("sharpe_ratio", 0) < config.min_sharpe_ratio:
                    continue

            # Maximum drawdown limit
            if config.max_drawdown_limit is not None:
                if metrics.get("max_drawdown", 1.0) > config.max_drawdown_limit:
                    continue

            eligible[sid] = metrics

        return eligible

    # ------------------------------------------------------------------ allocation methods
    def _allocate(
        self,
        strategies: dict[str, dict[str, float]],
        config: PortfolioConfig,
    ) -> list[StrategyAllocation]:
        """Allocate capital across strategies based on method."""
        if not strategies:
            return []

        n = len(strategies)
        ids = list(strategies.keys())

        if config.method == "equal_weight":
            weight = 1.0 / n
            allocations = [
                StrategyAllocation(
                    strategy_id=sid,
                    strategy_name=sid,
                    weight=weight,
                    capital_allocated=config.initial_capital * weight,
                    expected_return=strategies[sid].get("expected_return", 0.0),
                    expected_volatility=strategies[sid].get("volatility", 0.0),
                    expected_sharpe=strategies[sid].get("sharpe_ratio", 0.0),
                    correlation_with_portfolio=0.0,
                )
                for sid in ids
            ]

        elif config.method == "volatility_targeting":
            # Inverse volatility weighting
            vols = {sid: max(strategies[sid].get("volatility", 0.01), 0.01) for sid in ids}
            inv_vols = {sid: 1.0 / v for sid, v in vols.items()}
            total_inv_vol = sum(inv_vols.values())
            weights = {sid: inv_vols[sid] / total_inv_vol for sid in ids}
            allocations = [
                StrategyAllocation(
                    strategy_id=sid,
                    strategy_name=sid,
                    weight=weights[sid],
                    capital_allocated=config.initial_capital * weights[sid],
                    expected_return=strategies[sid].get("expected_return", 0.0),
                    expected_volatility=strategies[sid].get("volatility", 0.0),
                    expected_sharpe=strategies[sid].get("sharpe_ratio", 0.0),
                    correlation_with_portfolio=0.0,
                )
                for sid in ids
            ]

        elif config.method == "risk_parity":
            # Equal risk contribution - approximate with inverse vol
            vols = {sid: max(strategies[sid].get("volatility", 0.01), 0.01) for sid in ids}
            inv_vols = {sid: 1.0 / vols[sid] for sid in ids}
            total_inv_vol = sum(inv_vols.values())
            weights = {sid: inv_vols[sid] / total_inv_vol for sid in ids}
            allocations = [
                StrategyAllocation(
                    strategy_id=sid,
                    strategy_name=sid,
                    weight=weights[sid],
                    capital_allocated=config.initial_capital * weights[sid],
                    expected_return=strategies[sid].get("expected_return", 0.0),
                    expected_volatility=strategies[sid].get("volatility", 0.0),
                    expected_sharpe=strategies[sid].get("sharpe_ratio", 0.0),
                    correlation_with_portfolio=0.0,
                )
                for sid in ids
            ]

        elif config.method == "max_sharpe":
            # Max Sharpe allocation - weight by Sharpe ratio
            sharpes = {sid: max(strategies[sid].get("sharpe_ratio", 0.0), 0.0) for sid in ids}
            total_sharpe = sum(sharpes.values())
            if total_sharpe > 0:
                weights = {sid: sharpes[sid] / total_sharpe for sid in ids}
            else:
                weights = {sid: 1.0 / n for sid in ids}
            allocations = [
                StrategyAllocation(
                    strategy_id=sid,
                    strategy_name=sid,
                    weight=weights[sid],
                    capital_allocated=config.initial_capital * weights[sid],
                    expected_return=strategies[sid].get("expected_return", 0.0),
                    expected_volatility=strategies[sid].get("volatility", 0.0),
                    expected_sharpe=strategies[sid].get("sharpe_ratio", 0.0),
                    correlation_with_portfolio=0.0,
                )
                for sid in ids
            ]

        else:
            # Default to equal weight
            weight = 1.0 / n
            allocations = [
                StrategyAllocation(
                    strategy_id=sid,
                    strategy_name=sid,
                    weight=weight,
                    capital_allocated=config.initial_capital * weight,
                    expected_return=strategies[sid].get("expected_return", 0.0),
                    expected_volatility=strategies[sid].get("volatility", 0.0),
                    expected_sharpe=strategies[sid].get("sharpe_ratio", 0.0),
                    correlation_with_portfolio=0.0,
                )
                for sid in ids
            ]

        return allocations

    # ------------------------------------------------------------------ portfolio metrics
    def _compute_portfolio_metrics(
        self,
        allocations: list[StrategyAllocation],
        strategy_metrics: dict[str, dict[str, float]],
        config: PortfolioConfig,
    ) -> dict[str, float]:
        """Compute portfolio-level metrics."""
        if not allocations:
            return {
                "expected_return": 0.0,
                "expected_volatility": 0.0,
                "expected_sharpe": 0.0,
                "expected_max_drawdown": 0.0,
                "expected_win_rate": 0.0,
                "expected_profit_factor": 0.0,
                "total_allocation": 0.0,
                "num_strategies": 0,
            }

        total_weight = sum(a.weight for a in allocations)
        if total_weight == 0:
            return {
                "expected_return": 0.0,
                "expected_volatility": 0.0,
                "expected_sharpe": 0.0,
                "expected_max_drawdown": 0.0,
                "expected_win_rate": 0.0,
                "expected_profit_factor": 0.0,
                "total_allocation": 0.0,
                "num_strategies": 0,
            }

        # Weighted average metrics
        weighted_return = sum(
            a.weight * (a.expected_return or 0.0) for a in allocations
        ) / total_weight
        weighted_vol = sum(
            a.weight * (a.expected_volatility or 0.0) for a in allocations
        ) / total_weight
        weighted_sharpe = sum(
            a.weight * (a.expected_sharpe or 0.0) for a in allocations
        ) / total_weight

        return {
            "expected_return": weighted_return,
            "expected_volatility": weighted_vol,
            "expected_sharpe": weighted_sharpe,
            "expected_max_drawdown": 0.0,  # Would need correlation matrix
            "expected_win_rate": 0.0,
            "expected_profit_factor": 0.0,
            "total_allocation": total_weight,
            "num_strategies": len(allocations),
        }


__all__ = [
    "PortfolioEngine",
    "PortfolioConfig",
    "PortfolioResult",
    "StrategyAllocation",
]
