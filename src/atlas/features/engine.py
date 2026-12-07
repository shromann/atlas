"""Reusable feature engineering.

Features are computed using only information available at the relevant
prediction timestamp (look-ahead safe).  Each feature declares whether it is
safe to use at prediction time and the lookback window it requires.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class FeatureSpec:
    name: str
    compute: Callable[[pd.DataFrame], pd.Series]
    lookback_days: int
    lookahead_safe: bool = True
    description: str = ""


class FeatureEngine:
    """Computes features from a price/volume frame.

    Expected input columns: ``date``, ``symbol``, ``open``, ``high``, ``low``,
    ``close``, ``volume``.  All transforms are shift-safe (they use only
    information up to and including the current bar).
    """

    def __init__(self) -> None:
        self._specs: dict[str, FeatureSpec] = {}
        self._register_defaults()

    # ------------------------------------------------------------------ registry
    def register(self, spec: FeatureSpec) -> None:
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return list(self._specs.keys())

    # ------------------------------------------------------------------ compute
    def compute(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        features = features or self.names()
        out = df.copy()
        for name in features:
            spec = self._specs.get(name)
            if spec is None:
                raise KeyError(f"unknown feature: {name}")
            out[name] = spec.compute(out)
        return out

    # ------------------------------------------------------------------ defaults
    def _register_defaults(self) -> None:
        close = lambda d: d["close"].astype(float)
        volume = lambda d: d["volume"].astype(float)

        self.register(FeatureSpec(
            name="return_1d",
            compute=lambda d: close(d).pct_change(),
            lookback_days=1,
            description="One-day simple return",
        ))
        self.register(FeatureSpec(
            name="return_5d",
            compute=lambda d: close(d).pct_change(5),
            lookback_days=5,
            description="Five-day simple return",
        ))
        self.register(FeatureSpec(
            name="return_20d",
            compute=lambda d: close(d).pct_change(20),
            lookback_days=20,
            description="Twenty-day simple return",
        ))
        self.register(FeatureSpec(
            name="sma_20",
            compute=lambda d: close(d).rolling(20).mean(),
            lookback_days=20,
            description="20-day simple moving average",
        ))
        self.register(FeatureSpec(
            name="sma_50",
            compute=lambda d: close(d).rolling(50).mean(),
            lookback_days=50,
            description="50-day simple moving average",
        ))
        self.register(FeatureSpec(
            name="momentum_20",
            compute=lambda d: close(d) / close(d).shift(20) - 1.0,
            lookback_days=20,
            description="20-day momentum",
        ))
        self.register(FeatureSpec(
            name="realised_vol_20",
            compute=lambda d: close(d).pct_change().rolling(20).std() * np.sqrt(252),
            lookback_days=20,
            description="Annualised 20-day realised volatility",
        ))
        self.register(FeatureSpec(
            name="rsi_14",
            compute=lambda d: _rsi(close(d), 14),
            lookback_days=14,
            description="14-day RSI",
        ))
        self.register(FeatureSpec(
            name="atr_14",
            compute=lambda d: _atr(d, 14),
            lookback_days=14,
            description="14-day Average True Range",
        ))
        self.register(FeatureSpec(
            name="volume_zscore_20",
            compute=lambda d: (volume(d) - volume(d).rolling(20).mean()) / volume(d).rolling(20).std(),
            lookback_days=20,
            description="Volume z-score over 20 days",
        ))
        self.register(FeatureSpec(
            name="price_to_sma20",
            compute=lambda d: close(d) / d["close"].rolling(20).mean() - 1.0,
            lookback_days=20,
            description="Close relative to 20-day SMA",
        ))


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.ewm(alpha=1 / period, adjust=False).mean()
    roll_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = np.maximum(high - low, np.maximum(abs(high - prev_close), abs(low - prev_close)))
    return pd.Series(tr, index=df.index).rolling(period).mean()


__all__ = ["FeatureEngine", "FeatureSpec"]
