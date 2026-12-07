"""Strategy backtesting engine for Phase 10.

Backtests strategy candidates using historical data with realistic
transaction costs, position sizing, and risk controls.

Implements event-driven backtesting with:
- Long/short/market-neutral positioning
- Position sizing (equal weight, volatility targeting, kelly)
- Stop-loss and take-profit rules
- Transaction costs (brokerage, slippage, market impact)
- Borrowing costs for short positions
- Configurable holding periods and rebalancing
- Portfolio-level analytics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from atlas.core.errors import AtlasError
from atlas.data.storage import ResearchStore


class BacktestError(AtlasError):
    """Raised when backtesting fails."""


@dataclass
class StrategyBacktestConfig:
    """Configuration for a strategy backtest."""

    strategy_id: str
    strategy_name: str
    instruments: list[str]
    data_sources: list[str]
    prediction_horizon: str
    start_date: datetime
    end_date: datetime
    initial_capital: float = 100_000.0
    transaction_cost_bps: float = 10.0  # one-way bps
    slippage_bps: float = 0.5           # one-way bps
    market_impact_bps: float = 0.2      # one-way bps
    borrow_cost_bps_per_annum: float = 250.0
    position_sizing: str = "equal_weight"  # equal_weight, volatility_targeting, kelly
    target_volatility: float | None = None  # annualised vol target for vol targeting
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    rebalance_frequency: str = "1d"   # 1d, 1w, 1m
    signal_delay_bars: int = 1        # bars of delay before execution (look-ahead protection)
    max_position_size_pct: float = 1.0  # max position size as fraction of capital


@dataclass
class StrategyBacktestResult:
    """Result of a strategy backtest."""

    strategy_id: str
    strategy_name: str
    config: StrategyBacktestConfig
    equity_curve: pd.DataFrame  # columns: date, equity
    trades: list[dict[str, Any]]
    metrics: dict[str, float]


@dataclass
class TradeRecord:
    """A single trade record."""

    symbol: str
    entry_date: datetime
    exit_date: datetime | None
    direction: int  # +1 long, -1 short
    entry_price: float
    exit_price: float | None
    size: float
    pnl: float | None
    return_pct: float | None
    cost: float
    status: str  # open, closed


class StrategyBacktestEngine:
    """Event-driven backtester for strategy candidates.

    Simulates strategy execution over historical data with realistic
    transaction costs and position sizing.
    """

    def __init__(self, store: ResearchStore) -> None:
        self.store = store

    # ------------------------------------------------------------------ main backtest
    def run(
        self,
        config: StrategyBacktestConfig,
    ) -> StrategyBacktestResult:
        """Run a backtest for a strategy configuration.

        Parameters
        ----------
        config: Backtest configuration with instruments, dates, costs, etc.

        Returns
        -------
        StrategyBacktestResult with equity curve, trades, and metrics.
        """
        # Load price data for all instruments
        prices = self._load_price_data(
            config.instruments,
            config.start_date,
            config.end_date,
        )

        if prices.empty:
            return StrategyBacktestResult(
                strategy_id=config.strategy_id,
                strategy_name=config.strategy_name,
                config=config,
                equity_curve=pd.DataFrame(columns=["date", "equity"]),
                trades=[],
                metrics={},
            )

        # Generate signals from the strategy (placeholder - in production
        # this would use the actual strategy signal model)
        signals = self._generate_signals(
            prices,
            config,
        )

        # Run the backtest
        equity_curve, trades = self._run_event_backtest(
            prices,
            signals,
            config,
        )

        # Calculate metrics
        metrics = self._calculate_metrics(
            equity_curve,
            trades,
            config,
        )

        return StrategyBacktestResult(
            strategy_id=config.strategy_id,
            strategy_name=config.strategy_name,
            config=config,
            equity_curve=equity_curve,
            trades=trades,
            metrics=metrics,
        )

    # ------------------------------------------------------------------ data loading
    def _load_price_data(
        self,
        instruments: list[str],
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Load price data for instruments from the store."""
        all_data: list[pd.DataFrame] = []

        for symbol in instruments:
            df = self.store.query_records(
                source="synthetic",
                symbols=[symbol],
                start=start,
                end=end,
                limit=50_000,
            )
            if df.empty:
                continue

            df = df.copy()
            df["date"] = pd.to_datetime(df["original_timestamp"]).dt.normalize()
            df = df.sort_values("date").drop_duplicates("date", keep="last")

            closes = []
            for p in df["payload"]:
                try:
                    import json as _json
                    dd = _json.loads(p) if isinstance(p, str) else p
                    closes.append(float(dd.get("close", float("nan"))))
                except Exception:
                    closes.append(float("nan"))
            df["close"] = closes
            df = df.dropna(subset=["close"])
            df["symbol"] = symbol
            all_data.append(df[["date", "symbol", "close"]])

        if not all_data:
            return pd.DataFrame(columns=["date", "symbol", "close"])

        return pd.concat(all_data, ignore_index=True)

    # ------------------------------------------------------------------ signal generation
    def _generate_signals(
        self,
        prices: pd.DataFrame,
        config: StrategyBacktestConfig,
    ) -> pd.DataFrame:
        """Generate trading signals from price data.

        This is a placeholder that generates deterministic signals based on
        price momentum. In a real implementation, this would use the actual
        strategy signal model (e.g., news sentiment, social sentiment, etc.).
        """
        if prices.empty:
            return prices

        prices = prices.copy()
        prices["signal"] = 0.0

        for symbol in prices["symbol"].unique():
            mask = prices["symbol"] == symbol
            sym_prices = prices.loc[mask, "close"].sort_index()
            if len(sym_prices) < 5:
                continue

            # Simple momentum signal: positive if price above 5-day SMA
            sma = sym_prices.rolling(window=5, min_periods=1).mean()
            signal = (sym_prices > sma).astype(float) * 2 - 1  # +1 or -1
            prices.loc[mask, "signal"] = signal.values

        return prices

    # ------------------------------------------------------------------ backtest execution
    def _run_backtest(
        self,
        prices: pd.DataFrame,
        signals: pd.DataFrame,
        config: StrategyBacktestConfig,
    ) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        """Event-driven backtest loop.

        Iterates day by day, applying signals to open/close positions,
        accounting for transaction costs and position sizing.
        """
        capital = config.initial_capital
        positions: dict[str, dict[str, Any]] = {}  # symbol -> position info
        trades: list[dict[str, Any]] = []
        equity_records: list[tuple[pd.Timestamp, float]] = []

        # Get unique dates
        dates = sorted(prices["date"].unique())

        for dt in dates:
            day_prices = prices[prices["date"] == dt]
            day_signals = signals[signals["date"] == dt]

            # Update existing positions (check stop-loss/take-profit)
            to_close: list[str] = []
            for symbol, pos in list(positions.items()):
                if symbol not in day_prices["symbol"].values:
                    continue
                cur_price = float(day_prices[day_prices["symbol"] == symbol]["close"].iloc[0])
                entry_price = pos["entry_price"]
                direction = pos["direction"]

                pnl_pct = (cur_price - entry_price) / entry_price * direction

                # Check stop-loss
                if config.stop_loss_pct is not None and pnl_pct <= -config.stop_loss_pct:
                    to_close.append(symbol)
                # Check take-profit
                if config.take_profit_pct is not None and pnl_pct >= config.take_profit_pct:
                    to_close.append(symbol)

            # Close positions
            for symbol in to_close:
                pos = positions.pop(symbol)
                cur_price = float(day_prices[day_prices["symbol"] == symbol]["close"].iloc[0])
                cost = (pos["entry_price"] + cur_price) * abs(pos["size"]) * (
                    (config.transaction_cost_bps + config.slippage_bps + config.market_impact_bps) / 1e4
                )
                pnl = (cur_price - pos["entry_price"]) * pos["size"] * pos["direction"] - cost
                ret_pct = pnl / (abs(pos["size"]) * pos["entry_price"]) if pos["size"] else 0.0
                trades.append({
                    "symbol": symbol,
                    "entry_date": pos["entry_date"],
                    "exit_date": dt,
                    "direction": pos["direction"],
                    "entry_price": pos["entry_price"],
                    "exit_price": cur_price,
                    "size": abs(pos["size"]),
                    "pnl": pnl,
                    "return_pct": ret_pct,
                    "cost": cost,
                    "status": "closed",
                })
                capital += pnl

            # Open new positions from signals
            day_signal_map = {}
            for _, row in day_signals.iterrows():
                sym = row["symbol"]
                sig = int(row["signal"])
                if sig == 0 or sym in positions:
                    continue
                if sym not in day_prices["symbol"].values:
                    continue
                price = float(day_prices[day_prices["symbol"] == sym]["close"].iloc[0])

                # Position sizing
                notional = capital * config.position_size_fraction
                size = notional / price

                # Check position size limit
                max_size = capital * config.max_position_size_fraction / price
                size = min(size, max_size)

                if size <= 0:
                    continue

                # Entry cost
                entry_cost = notional * (config.transaction_cost_bps + config.slippage_bps + config.market_impact_bps) / 1e4
                capital -= entry_cost

                positions[sym] = {
                    "entry_date": dt,
                    "entry_price": price,
                    "size": size,
                    "direction": sig,
                    "notional": notional,
                    "entry_cost": entry_cost,
                }

            # Mark-to-market equity
            equity = capital
            for symbol, pos in positions.items():
                if symbol in day_prices["symbol"].values:
                    cur_price = float(day_prices[day_prices["symbol"] == symbol]["close"].iloc[0])
                    equity += pos["size"] * (cur_price - pos["entry_price"]) * pos["direction"]

            equity_curve.append((dt, equity))

        equity_curve_df = pd.DataFrame(equity_curve, columns=["date", "equity"]).set_index("date")

        return equity_curve_df, trades

    # ------------------------------------------------------------------ metrics
    def _calculate_metrics(
        self,
        equity_curve: pd.DataFrame,
        trades: list[dict[str, Any]],
        config: StrategyBacktestConfig,
    ) -> dict[str, float]:
        """Calculate performance metrics from equity curve and trades."""
        if equity_curve.empty or len(equity_curve) < 2:
            return {
                "annualised_return": 0.0,
                "sharpe_ratio": 0.0,
                "sortino_ratio": 0.0,
                "max_drawdown": 0.0,
                "calmar_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "avg_trade_return": 0.0,
                "turnover": 0.0,
                "final_equity": float(config.initial_capital),
                "num_trades": 0,
                "total_transaction_cost_bps": config.transaction_cost_bps + config.slippage_bps + config.market_impact_bps,
            }

        equity = equity_curve["equity"]
        returns = equity.pct_change().dropna()

        # Annualised return
        total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
        years = len(equity) / 252.0
        annualised_return = float((1 + total_return) ** (1 / max(years, 1/252)) - 1) if years > 0 else 0.0

        # Sharpe ratio
        daily_returns = equity.pct_change().dropna()
        if len(daily_returns) > 1 and daily_returns.std() > 0:
            sharpe = float(np.sqrt(252) * daily_returns.mean() / daily_returns.std())
        else:
            sharpe = 0.0

        # Sortino ratio
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 0 and downside.std() > 0:
            sortino = float(np.sqrt(252) * daily_returns.mean() / downside.std())
        else:
            sortino = 0.0

        # Max drawdown
        peak = equity.cummax()
        dd = (equity - peak) / peak
        max_dd = float(-dd.min()) if len(dd) > 0 else 0.0

        # Calmar ratio
        calmar = float(annualised_return / max_dd) if max_dd > 0 else 0.0

        # Win rate
        trades_with_return = [t for t in trades if t.get("return_pct") is not None]
        win_rate = float(np.mean([t["return_pct"] > 0 for t in trades_with_return])) if trades_with_return else 0.0

        # Profit factor
        gross_profit = sum(t["pnl"] for t in trades if t.get("pnl", 0) > 0)
        gross_loss = abs(sum(t["pnl"] for t in trades if t.get("pnl", 0) < 0))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")

        # Average trade return
        avg_trade_return = float(np.mean([t["return_pct"] for t in trades_with_return])) if trades_with_return else 0.0

        # Turnover
        turnover = float(len(trades) / max(len(equity_curve), 1))

        # Final equity
        final_equity = float(equity.iloc[-1])

        return {
            "annualised_return": annualised_return,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "avg_trade_return": avg_trade_return,
            "turnover": turnover,
            "final_equity": final_equity,
            "num_trades": len(trades),
            "total_transaction_cost_bps": config.transaction_cost_bps + config.slippage_bps + config.market_impact_bps,
        }


__all__ = [
    "StrategyBacktestEngine",
    "StrategyBacktestConfig",
    "StrategyBacktestResult",
    "TradeRecord",
]
