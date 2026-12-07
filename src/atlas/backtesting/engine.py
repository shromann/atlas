"""Backtesting engine.

Converts successful research hypotheses into executable trading strategies and
measures performance after realistic transaction costs.  This is a simulation
only — no live orders are placed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    symbols: list[str]
    start: date
    end: date
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 10.0  # one-way, per trade
    slippage_bps: float = 1.0
    borrow_cost_bps_per_annum: float = 250.0
    position_size_fraction: float = 0.1  # fraction of capital per position
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None


@dataclass
class Trade:
    symbol: str
    entry_date: date
    exit_date: date
    direction: int  # +1 long, -1 short
    entry_price: float
    exit_price: float
    size: float
    pnl: float
    return_pct: float
    cost: float


@dataclass
class BacktestResult:
    strategy_id: str
    config: BacktestConfig
    equity_curve: pd.DataFrame  # columns: date, equity
    trades: list[Trade]
    metrics: dict[str, float]


def annualised_return(equity: pd.Series, periods_per_year: int = 252) -> float:
    if equity.size < 2:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0]
    years = equity.size / periods_per_year
    if years <= 0:
        return 0.0
    return float(total ** (1 / years) - 1)


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.std() == 0 or returns.size < 2:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std())


def sortino_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    downside = returns[returns < 0]
    if downside.std() == 0 or returns.size < 2:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / downside.std())


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(-dd.min()) if dd.size else 0.0


def calmar_ratio(returns: pd.Series, equity: pd.Series, periods_per_year: int = 252) -> float:
    mdd = max_drawdown(equity)
    if mdd == 0:
        return 0.0
    return float(annualised_return(equity, periods_per_year) / mdd)


class BacktestEngine:
    """Simple event-driven backtester for long/short strategies.

    The strategy supplies a signal per symbol/date (+1 long, -1 short, 0 flat).
    Positions are sized by ``position_size_fraction`` of capital and held for
    the configurable holding period unless a stop/take-profit triggers.
    """

    def __init__(self, store=None) -> None:
        self.store = store

    def run(
        self,
        strategy_id: str,
        prices: pd.DataFrame,  # columns: date, symbol, close
        signals: pd.DataFrame,  # columns: date, symbol, signal (+1/-1/0)
        config: BacktestConfig,
    ) -> BacktestResult:
        prices = prices.copy()
        prices["date"] = pd.to_datetime(prices["date"])
        signals = signals.copy()
        signals["date"] = pd.to_datetime(signals["date"])

        mask = (prices["date"] >= pd.Timestamp(config.start)) & (prices["date"] <= pd.Timestamp(config.end))
        prices = prices.loc[mask].sort_values(["date", "symbol"])
        signals = signals.loc[(signals["date"] >= pd.Timestamp(config.start))
                              & (signals["date"] <= pd.Timestamp(config.end))]

        # Pivot prices to wide form.
        pivot = prices.pivot_table(index="date", columns="symbol", values="close").sort_index()
        pivot = pivot.reindex(sorted(set(pivot.index) | set(signals["date"]))).ffill()

        capital = config.initial_capital
        equity_records: list[tuple[pd.Timestamp, float]] = []
        trades: list[Trade] = []
        positions: dict[str, dict[str, Any]] = {}  # symbol -> position info

        for dt in pivot.index:
            day_prices = pivot.loc[dt]
            # Update open positions: check stop / take profit.
            to_close: list[str] = []
            for sym, pos in list(positions.items()):
                if sym not in day_prices.index or pd.isna(day_prices[sym]):
                    continue
                cur_price = float(day_prices[sym])
                pnl_pct = (cur_price - pos["entry_price"]) / pos["entry_price"] * pos["direction"]
                hit_stop = (config.stop_loss_pct is not None and pnl_pct <= -config.stop_loss_pct)
                hit_target = (config.take_profit_pct is not None and pnl_pct >= config.take_profit_pct)
                if hit_stop or hit_target:
                    to_close.append(sym)

            for sym in to_close:
                pos = positions.pop(sym)
                exit_price = float(day_prices[sym])
                cost = (pos["entry_price"] + exit_price) * abs(pos["size"]) * (
                    (config.transaction_cost_bps + config.slippage_bps) / 1e4
                )
                pnl = (exit_price - pos["entry_price"]) * pos["size"] * pos["direction"] - cost
                ret_pct = pnl / (abs(pos["size"]) * pos["entry_price"]) if pos["size"] else 0.0
                trades.append(Trade(
                    symbol=sym, entry_date=pos["entry_date"], exit_date=dt.date(),
                    direction=pos["direction"], entry_price=pos["entry_price"],
                    exit_price=exit_price, size=abs(pos["size"]), pnl=pnl, return_pct=ret_pct, cost=cost,
                ))
                capital += pnl

            # Open new positions from today's signal (executed at next open approximated by close).
            day_signal = signals[signals["date"] == dt]
            for _, row in day_signal.iterrows():
                sym = row["symbol"]
                sig = int(row["signal"])
                if sym == "" or sig == 0 or sym in positions:
                    continue
                if sym not in day_prices.index or pd.isna(day_prices[sym]):
                    continue
                price = float(day_prices[sym])
                notional = capital * config.position_size_fraction
                size = notional / price
                entry_cost = notional * (config.transaction_cost_bps + config.slippage_bps) / 1e4
                capital -= entry_cost
                positions[sym] = {
                    "entry_date": dt.date(), "entry_price": price, "size": size,
                    "direction": sig, "notional": notional,
                }

            # Mark-to-market equity.
            mkt = capital
            for sym, pos in positions.items():
                if sym in day_prices.index and not pd.isna(day_prices[sym]):
                    mkt += pos["size"] * (float(day_prices[sym]) - pos["entry_price"]) * pos["direction"]
            equity_records.append((dt, mkt))

        equity_curve = pd.DataFrame(equity_records, columns=["date", "equity"]).set_index("date")
        returns = equity_curve["equity"].pct_change().dropna()
        metrics = {
            "annualised_return": annualised_return(equity_curve["equity"]),
            "sharpe_ratio": sharpe_ratio(returns),
            "sortino_ratio": sortino_ratio(returns),
            "max_drawdown": max_drawdown(equity_curve["equity"]),
            "calmar_ratio": calmar_ratio(returns, equity_curve["equity"]),
            "win_rate": float(np.mean([t.return_pct > 0 for t in trades])) if trades else 0.0,
            "profit_factor": float(
                sum(t.pnl for t in trades if t.pnl > 0) / max(sum(-t.pnl for t in trades if t.pnl < 0), 1e-9)
            ) if trades else 0.0,
            "avg_trade_return": float(np.mean([t.return_pct for t in trades])) if trades else 0.0,
            "turnover": float(len(trades)) / max(len(equity_curve), 1),
            "final_equity": float(equity_curve["equity"].iloc[-1]) if len(equity_curve) else capital,
            "num_trades": len(trades),
        }

        return BacktestResult(strategy_id=strategy_id, config=config,
                              equity_curve=equity_curve, trades=trades, metrics=metrics)


__all__ = [
    "BacktestEngine", "BacktestConfig", "BacktestResult", "Trade",
    "annualised_return", "sharpe_ratio", "sortino_ratio", "max_drawdown", "calmar_ratio",
]
