"""Market regime classification.

Classifies market regimes using statistical and machine learning methods:

* Bull / bear markets (trend direction)
* High-volatility / low-volatility regimes (volatility level)
* Trending / mean-reverting markets (autocorrelation / Hurst exponent)
* Liquidity stress (volume spikes, spread widening)

Regimes are detected on rolling windows and stored for regime-sensitive
analysis of previously discovered relationships.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

try:  # hmmlearn is optional
    from hmmlearn.hmm import GaussianHMM  # type: ignore

    _HAS_HMM = True
except Exception:  # pragma: no cover - hmmlearn optional
    _HAS_HMM = False


@dataclass
class RegimeDetectionResult:
    """Result of regime detection on a price series."""

    symbol: str
    regime_type: str  # "trend", "volatility", "memory", "liquidity"
    regime_label: str  # e.g. "bull", "bear", "high_vol", "trending"
    start_date: date
    end_date: date
    confidence: float
    features: dict[str, float]


class RegimeDetector:
    """Market regime classification using statistical methods.

    Methods are deterministic and do not require LLM reasoning.
    """

    # ------------------------------------------------------------------ trend regimes (bull/bear)
    def detect_trend_regime(
        self,
        prices: pd.Series,
        window: int = 60,
        threshold: float = 0.0,
    ) -> list[RegimeDetectionResult]:
        """Classify bull/bear regimes using rolling returns.

        Bull: rolling return above threshold. Bear: below -threshold.
        Otherwise: neutral/sideways.
        """
        prices = prices.dropna().astype(float)
        returns = prices.pct_change(window).dropna()
        results: list[RegimeDetectionResult] = []

        for ts in returns.index:
            ret = float(returns.loc[ts])
            if ret > threshold:
                label = "bull"
            elif ret < -threshold:
                label = "bear"
            else:
                label = "neutral"
            confidence = min(abs(ret) / max(threshold, 1e-6), 1.0) if threshold > 0 else 0.5
            results.append(RegimeDetectionResult(
                symbol="",  # set by caller
                regime_type="trend",
                regime_label=label,
                start_date=ts.date(),
                end_date=ts.date(),
                confidence=confidence,
                features={"rolling_return": ret},
            ))
        return results

    # ------------------------------------------------------------------ volatility regimes
    def detect_volatility_regime(
        self,
        returns: pd.Series,
        window: int = 20,
        high_vol_quantile: float = 0.75,
        low_vol_quantile: float = 0.25,
    ) -> list[RegimeDetectionResult]:
        """Classify high/low volatility regimes using rolling realised vol."""
        returns = returns.dropna().astype(float)
        rolling_vol = returns.rolling(window).std() * np.sqrt(252)
        high_thresh = float(rolling_vol.quantile(high_vol_quantile))
        low_thresh = float(rolling_vol.quantile(low_vol_quantile))
        results: list[RegimeDetectionResult] = []

        for ts, vol in rolling_vol.dropna().items():
            if vol >= high_thresh:
                label = "high_vol"
            elif vol <= low_thresh:
                label = "low_vol"
            else:
                label = "normal_vol"
            confidence = float(min(abs(vol - rolling_vol.mean()) / max(rolling_vol.std(), 1e-6), 1.0))
            results.append(RegimeDetectionResult(
                symbol="",
                regime_type="volatility",
                regime_label=label,
                start_date=ts.date(),
                end_date=ts.date(),
                confidence=confidence,
                features={"realised_vol": float(vol)},
            ))
        return results

    # ------------------------------------------------------------------ memory regimes (trending / mean-reverting)
    def detect_memory_regime(
        self,
        prices: pd.Series,
        window: int = 60,
        hurst_threshold: float = 0.55,
    ) -> list[RegimeDetectionResult]:
        """Classify trending vs mean-reverting using the Hurst exponent.

        Hurst > 0.5 + threshold: trending (momentum).
        Hurst < 0.5 - threshold: mean-reverting.
        Otherwise: random walk.
        """
        prices = prices.dropna().astype(float)
        results: list[RegimeDetectionResult] = []

        for i in range(window, len(prices)):
            window_prices = prices.iloc[i - window : i]
            hurst = self._hurst_exponent(window_prices.values)
            if hurst > hurst_threshold:
                label = "trending"
            elif hurst < (1.0 - hurst_threshold):
                label = "mean_reverting"
            else:
                label = "random_walk"
            confidence = float(abs(hurst - 0.5) * 2)
            results.append(RegimeDetectionResult(
                symbol="",
                regime_type="memory",
                regime_label=label,
                start_date=window_prices.index[0].date(),
                end_date=window_prices.index[-1].date(),
                confidence=min(confidence, 1.0),
                features={"hurst": hurst},
            ))
        return results

    # ------------------------------------------------------------------ liquidity stress
    def detect_liquidity_stress(
        self,
        volume: pd.Series,
        returns: pd.Series,
        window: int = 20,
        vol_spike_multiplier: float = 3.0,
    ) -> list[RegimeDetectionResult]:
        """Classify liquidity stress using volume spikes and return dispersion."""
        volume = volume.dropna().astype(float)
        returns = returns.dropna().astype(float)
        common = volume.index.intersection(returns.index)
        volume = volume.loc[common]
        returns = returns.loc[common]

        vol_median_series = volume.rolling(window).median()
        vol_median_series = vol_median_series.replace(0, np.nan)
        vol_ratio = volume / vol_median_series
        ret_abs = returns.abs()

        results: list[RegimeDetectionResult] = []
        for ts in common:
            vr = float(vol_ratio.loc[ts]) if ts in vol_ratio.index else 1.0
            ra = float(ret_abs.loc[ts]) if ts in ret_abs.index else 0.0
            if vr > vol_spike_multiplier and ra > float(ret_abs.rolling(window).mean().loc[ts]):
                label = "liquidity_stress"
            elif vr > vol_spike_multiplier:
                label = "volume_spike"
            else:
                label = "normal_liquidity"
            confidence = float(min(vr / vol_spike_multiplier, 1.0))
            results.append(RegimeDetectionResult(
                symbol="",
                regime_type="liquidity",
                regime_label=label,
                start_date=ts.date(),
                end_date=ts.date(),
                confidence=confidence,
                features={"volume_ratio": vr, "abs_return": ra},
            ))
        return results

    # ------------------------------------------------------------------ HMM regime detection (optional)
    def detect_hmm_regimes(
        self,
        returns: pd.Series,
        n_regimes: int = 3,
        window: int = 252,
    ) -> list[RegimeDetectionResult]:
        """Hidden Markov Model regime detection (requires hmmlearn).

        Fits a Gaussian HMM on rolling windows of returns to identify
        latent market regimes.
        """
        if not _HAS_HMM:
            return []  # hmmlearn not available

        returns = returns.dropna().astype(float)
        results: list[RegimeDetectionResult] = []

        for i in range(window, len(returns)):
            window_rets = returns.iloc[i - window : i].values.reshape(-1, 1)
            try:
                model = GaussianHMM(
                    n_components=n_regimes,
                    covariance_type="full",
                    n_iter=100,
                    random_state=42,
                )
                model.fit(window_rets)
                hidden_states = model.predict(window_rets)
                current_state = int(hidden_states[-1])
                # Map state to label by mean return of that state.
                state_means = [
                    float(window_rets[hidden_states == s].mean()) for s in range(n_regimes)
                ]
                state_labels = self._map_hmm_states(state_means)
                label = state_labels.get(current_state, f"regime_{current_state}")
                confidence = float(max(model.predict_proba(window_rets)[-1]))
                results.append(RegimeDetectionResult(
                    symbol="",
                    regime_type="hmm",
                    regime_label=label,
                    start_date=returns.index[i - window].date(),
                    end_date=returns.index[i].date(),
                    confidence=confidence,
                    features={"hmm_state": float(current_state)},
                ))
            except Exception:  # pragma: no cover - HMM can fail on degenerate data
                continue
        return results

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _hurst_exponent(prices: np.ndarray) -> float:
        """Estimate Hurst exponent using the rescaled range (R/S) method."""
        prices = np.asarray(prices, dtype=float)
        n = prices.size
        if n < 10:
            return 0.5
        log_prices = np.log(prices)
        returns = np.diff(log_prices)
        if returns.size < 5:
            return 0.5

        # R/S analysis across multiple lags.
        lags = [2, 5, 10, 20, min(40, n // 4)]
        lags = [l for l in lags if l < n]
        if not lags:
            return 0.5

        rs_values = []
        for lag in lags:
            # Divide into non-overlapping blocks.
            n_blocks = n // lag
            rs_block = []
            for b in range(n_blocks):
                block = returns[b * lag : (b + 1) * lag]
                if block.size < 2:
                    continue
                mean_ret = np.mean(block)
                dev = block - mean_ret
                cum_dev = np.cumsum(dev)
                r = np.max(cum_dev) - np.min(cum_dev)
                s = np.std(block, ddof=1)
                if s > 0:
                    rs_block.append(r / s)
            if rs_block:
                rs_values.append(np.mean(rs_block))

        if len(rs_values) < 2:
            return 0.5

        # Hurst = slope of log(R/S) vs log(lag).
        valid = [(l, rs) for l, rs in zip(lags, rs_values, strict=True) if rs > 0]
        if len(valid) < 2:
            return 0.5
        log_lags = np.log([l for l, _ in valid])
        log_rs = np.log([rs for _, rs in valid])
        slope = np.polyfit(log_lags, log_rs, 1)[0]
        return float(np.clip(slope, 0.0, 1.0))

    @staticmethod
    def _map_hmm_states(state_means: list[float]) -> dict[int, str]:
        """Map HMM states to regime labels by mean return."""
        sorted_states = sorted(range(len(state_means)), key=lambda s: state_means[s])
        labels = {}
        n = len(sorted_states)
        for rank, state in enumerate(sorted_states):
            if n == 3:
                labels[state] = ["bear", "neutral", "bull"][rank]
            elif n == 2:
                labels[state] = ["bear", "bull"][rank]
            else:
                labels[state] = f"regime_{state}"
        return labels


def classify_regimes(
    prices: pd.Series,
    volume: pd.Series | None = None,
) -> dict[str, list[RegimeDetectionResult]]:
    """Convenience: run all regime detectors on a price/volume series.

    Returns a dict keyed by regime type.
    """
    detector = RegimeDetector()
    returns = prices.pct_change().dropna()

    results: dict[str, list[RegimeDetectionResult]] = {
        "trend": detector.detect_trend_regime(prices),
        "volatility": detector.detect_volatility_regime(returns),
        "memory": detector.detect_memory_regime(prices),
    }
    if volume is not None:
        results["liquidity"] = detector.detect_liquidity_stress(volume, returns)

    # Annotate symbol.
    symbol = getattr(prices, "name", "UNKNOWN")
    for regs in results.values():
        for r in regs:
            r.symbol = symbol

    return results


__all__ = [
    "RegimeDetectionResult",
    "RegimeDetector",
    "classify_regimes",
]
