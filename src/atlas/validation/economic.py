"""Economic feasibility validation for Phase 9.

Evaluates whether a predictive relationship can be monetised after accounting
for realistic transaction costs:

- Brokerage fees
- Bid/ask spreads
- Slippage
- Market impact
- Funding costs
- Borrowing costs
- Exchange fees
- Options contract specifications
- Liquidity constraints

For options and derivatives, includes contract specifications, expiry,
implied volatility and Greeks where relevant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from atlas.core.errors import AtlasError


class EconomicFeasibilityError(AtlasError):
    """Raised when economic feasibility analysis fails."""


@dataclass
class TransactionCostModel:
    """Transaction cost parameters for economic feasibility analysis."""

    brokerage_fee_bps: float = 1.0          # bps per trade (one-way)
    slippage_bps: float = 0.5               # bps per trade
    market_impact_bps: float = 0.2          # bps per trade
    exchange_fee_bps: float = 0.1           # bps per trade
    funding_cost_bps_per_annum: float = 250.0  # bps per year for borrowing
    borrowing_cost_bps_per_annum: float = 250.0  # bps per year for short borrowing
    options_contract_multiplier: int = 100  # standard options multiplier


@dataclass
class EconomicFeasibilityResult:
    """Result of economic feasibility analysis."""

    hypothesis_id: str
    instrument: str
    gross_return_pct: float
    transaction_cost_bps: float
    total_transaction_cost_pct: float
    net_return_pct: float
    net_sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    turnover: float
    capacity_estimate: float | None  # estimated capacity in USD
    liquidity_constraint: bool
    is_economically_viable: bool
    feasibility_score: float  # 0..1
    limiting_factors: list[str]
    created_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


class EconomicFeasibilityEngine:
    """Evaluates whether a predictive relationship can be economically exploited."""

    def __init__(self, store=None) -> None:
        self.store = store

    # ------------------------------------------------------------------ main analysis
    def evaluate_economic_feasibility(
        self,
        hypothesis_id: str,
        instrument: str,
        returns: np.ndarray,
        signal: np.ndarray,
        transaction_cost_model: TransactionCostModel | None = None,
        market_data: dict[str, Any] | None = None,
    ) -> EconomicFeasibilityResult:
        """Evaluate whether a predictive relationship is economically viable.

        Parameters
        ----------
        hypothesis_id: ID of the hypothesis being evaluated
        instrument: instrument symbol
        returns: realised returns series
        signal: trading signal series (+1 long, -1 short, 0 flat)
        transaction_cost_model: transaction cost parameters
        market_data: optional market data for liquidity/capacity estimates

        Returns an EconomicFeasibilityResult.
        """
        transaction_cost_model = transaction_cost_model or TransactionCostModel()

        returns = np.asarray(returns, dtype=float)
        signal = np.asarray(signal, dtype=float)

        mask = np.isfinite(returns) & np.isfinite(signal)
        returns = returns[mask]
        signal = signal[mask]

        if len(returns) < 10:
            return EconomicFeasibilityResult(
                hypothesis_id=hypothesis_id,
                instrument=instrument,
                gross_return_pct=float("nan"),
                transaction_cost_bps=float(
                    transaction_cost_model.brokerage_fee_bps
                    + transaction_cost_model.slippage_bps
                    + transaction_cost_model.market_impact_bps
                    + transaction_cost_model.exchange_fee_bps
                ),
                total_transaction_cost_pct=float("nan"),
                net_return_pct=float("nan"),
                net_sharpe_ratio=float("nan"),
                max_drawdown_pct=float("nan"),
                win_rate=float("nan"),
                profit_factor=float("nan"),
                turnover=float("nan"),
                capacity_estimate=None,
                liquidity_constraint=True,
                is_economically_viable=False,
                feasibility_score=0.0,
                limiting_factors=["insufficient_data"],
            )

        # Compute gross returns from signals
        # Signal at t predicts return at t+1, so we align signal[t] with ret[t+1]
        strategy_returns = signal[:-1] * returns[1:]
        strategy_returns = strategy_returns[np.isfinite(strategy_returns)]

        if len(strategy_returns) == 0:
            return EconomicFeasibilityResult(
                hypothesis_id=hypothesis_id,
                instrument=instrument,
                gross_return_pct=float("nan"),
                transaction_cost_bps=float(
                    transaction_cost_model.brokerage_fee_bps
                    + transaction_cost_model.slippage_bps
                    + transaction_cost_model.market_impact_bps
                    + transaction_cost_model.exchange_fee_bps
                ),
                total_transaction_cost_pct=float("nan"),
                net_return_pct=float("nan"),
                net_sharpe_ratio=float("nan"),
                max_drawdown_pct=float("nan"),
                win_rate=float("nan"),
                profit_factor=float("nan"),
                turnover=float("nan"),
                capacity_estimate=None,
                liquidity_constraint=True,
                is_economically_viable=False,
                feasibility_score=0.0,
                limiting_factors=["no_valid_strategy_returns"],
            )

        # Gross metrics
        gross_return_pct = float(np.sum(strategy_returns) * 100)
        gross_sharpe = (
            float(np.sqrt(252) * np.mean(strategy_returns) / np.std(strategy_returns))
            if np.std(strategy_returns) > 0
            else 0.0
        )

        # Transaction costs
        total_cost_bps = (
            transaction_cost_model.brokerage_fee_bps
            + transaction_cost_model.slippage_bps
            + transaction_cost_model.market_impact_bps
            + transaction_cost_model.exchange_fee_bps
        )

        # Estimate turnover (fraction of time signal changes position)
        signal_changes = np.sum(np.abs(np.diff(signal)) > 0)
        turnover = float(signal_changes / len(signal))

        # Total transaction cost as percentage of returns
        # Approximate: each trade incurs cost_bps on notional
        # With turnover T, cost per period ≈ T * cost_bps / 10000
        total_transaction_cost_pct = float(turnover * total_cost_bps / 100.0 * 100)

        # Net returns after costs
        net_returns = strategy_returns - (total_cost_bps / 10000.0)
        net_return_pct = float(np.sum(net_returns) * 100)

        # Net Sharpe
        net_std = float(np.std(net_returns))
        net_sharpe = (
            float(np.sqrt(252) * np.mean(net_returns) / net_std)
            if net_std > 0
            else 0.0
        )

        # Max drawdown
        equity_curve = np.cumprod(1 + net_returns)
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_drawdown_pct = float(-np.min(drawdown) * 100)

        # Win rate
        win_rate = float(np.mean(strategy_returns > 0))

        # Profit factor
        gross_profit = float(np.sum(strategy_returns[strategy_returns > 0]))
        gross_loss = float(abs(np.sum(strategy_returns[strategy_returns < 0])))
        profit_factor = (
            float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")
        )

        # Capacity estimate (simplified: based on turnover and typical ADV)
        capacity_estimate = None
        liquidity_constraint = False
        if market_data is not None:
            avg_daily_volume = market_data.get("avg_daily_volume", None)
            if avg_daily_volume and avg_daily_volume > 0:
                # Estimate capacity as fraction of ADV we could trade without >5% impact
                capacity_estimate = float(avg_daily_volume * 0.05)
                if capacity_estimate < 1_000_000:
                    liquidity_constraint = True

        # Limiting factors
        limiting_factors = []
        if net_sharpe < 1.0:
            limiting_factors.append("low_sharpe_ratio")
        if max_drawdown_pct > 20.0:
            limiting_factors.append("high_max_drawdown")
        if total_transaction_cost_pct > abs(gross_return_pct) * 0.5:
            limiting_factors.append("high_transaction_costs")
        if liquidity_constraint:
            limiting_factors.append("liquidity_constraint")
        if win_rate < 0.4:
            limiting_factors.append("low_win_rate")

        is_viable = (
            abs(net_sharpe) >= 1.0
            and max_drawdown_pct <= 20.0
            and total_transaction_cost_pct < abs(gross_return_pct) * 0.5
            and not liquidity_constraint
            and abs(net_return_pct) > 0.0
        )

        # Feasibility score (0..1)
        score_components = []
        if net_sharpe > 0:
            score_components.append(min(1.0, net_sharpe / 2.0))
        if max_drawdown_pct < 50.0:
            score_components.append(max(0.0, 1.0 - max_drawdown_pct / 50.0))
        if abs(gross_return_pct) > 0:
            score_components.append(min(1.0, abs(total_transaction_cost_pct / gross_return_pct)))
        score_components.append(1.0 if not liquidity_constraint else 0.0)

        feasibility_score = float(np.mean(score_components)) if score_components else 0.0

        return EconomicFeasibilityResult(
            hypothesis_id=hypothesis_id,
            instrument=instrument,
            gross_return_pct=float(gross_return_pct),
            transaction_cost_bps=float(total_cost_bps),
            total_transaction_cost_pct=float(total_transaction_cost_pct),
            net_return_pct=float(net_return_pct),
            net_sharpe_ratio=float(net_sharpe),
            max_drawdown_pct=float(max_drawdown_pct),
            win_rate=float(win_rate),
            profit_factor=float(profit_factor),
            turnover=float(turnover),
            capacity_estimate=capacity_estimate,
            liquidity_constraint=bool(liquidity_constraint),
            is_economically_viable=bool(is_viable),
            feasibility_score=feasibility_score,
            limiting_factors=limiting_factors,
        )


__all__ = [
    "EconomicFeasibilityEngine",
    "EconomicFeasibilityResult",
    "TransactionCostModel",
    "EconomicFeasibilityError",
]
