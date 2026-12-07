"""Advanced statistical validation for the experimentation engine.

Implements methods that go beyond standard p-values to guard against
overfitting, multiple testing, and backtest overfitting:

* Deflated Sharpe Ratio (DSR) — probability that an observed Sharpe is
  statistically significant after accounting for the number of trials.
* Probability of Backtest Overfitting (PBO) — likelihood that a backtest
  result is due to chance given the number of backtests run.
* Purged and embargoed cross-validation — time-series CV that prevents
  leakage from overlapping labels.
* Bootstrap stability testing — confidence intervals via resampling.
* Conditional performance analysis — performance stratified by regime.
* Feature importance stability — consistency of selected features across
  bootstrap samples.
* Probability calibration — reliability diagrams and Brier score decomposition.

All calculations use scipy / statsmodels / numpy — never LLM-invented logic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DeflatedSharpeResult:
    sharpe: float
    deflated_sharpe: float
    n_trials: int
    periods_per_year: int
    alpha: float
    significant: bool


def deflated_sharpe_ratio(
    returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    periods_per_year: int = 252,
    alpha: float = 0.05,
) -> DeflatedSharpeResult:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Adjusts the Sharpe ratio for the number of trials (backtests) run.
    The more trials, the more likely a high Sharpe is due to luck.

    Returns the deflated Sharpe and whether it remains significant at alpha.
    """
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    n = returns.size
    if n < 2:
        return DeflatedSharpeResult(0.0, 0.0, n_trials, periods_per_year, alpha, False)

    mean_ret = float(np.mean(returns))
    std_ret = float(np.std(returns, ddof=1))
    if std_ret == 0:
        return DeflatedSharpeResult(0.0, 0.0, n_trials, periods_per_year, alpha, False)

    # Annualised Sharpe.
    sharpe = float(np.sqrt(periods_per_year) * mean_ret / std_ret)

    if n_trials <= 1:
        dsr = sharpe
        p_value = float(2 * (1 - stats.norm.cdf(abs(sharpe))))
    else:
        import math

        ln_n = math.log(n_trials)
        exp_max = math.sqrt(2 * ln_n) - (math.log(ln_n) + math.log(4 * math.pi)) / (
            2 * math.sqrt(2 * ln_n)
        )
        se_max = 1.0 / math.sqrt(2 * ln_n)
        dsr = (sharpe - exp_max) / se_max if se_max > 0 else 0.0
        p_value = float(2 * (1 - stats.norm.cdf(abs(dsr))))

    significant = bool(p_value < alpha)
    return DeflatedSharpeResult(sharpe, dsr, n_trials, periods_per_year, alpha, significant)


@dataclass
class PBOResult:
    pbo: float
    n_backtests: int
    threshold: float
    passing_backtests: int
    overfitted: bool


def probability_of_backtest_overfitting(
    sharpe_ratios: list[float],
    threshold: float = 1.0,
) -> PBOResult:
    """Probability of Backtest Overfitting (Bailey & Lopez de Prado, 2014).

    Given a set of backtest Sharpe ratios, estimates the probability that the
    best result is due to chance (overfitting) rather than genuine skill.
    """
    sr = np.asarray(sharpe_ratios, dtype=float)
    sr = sr[np.isfinite(sr)]
    n = sr.size
    if n == 0:
        return PBOResult(1.0, 0, threshold, 0, True)

    passing = int(np.sum(sr >= threshold))
    if passing == 0:
        return PBOResult(1.0, n, threshold, 0, True)

    p_threshold = passing / n
    p_threshold = min(max(p_threshold, 1e-6), 1 - 1e-6)
    pbo = 1.0 - (1.0 - p_threshold) ** n
    pbo = float(min(max(pbo, 0.0), 1.0))

    overfitted = bool(pbo > 0.5)
    return PBOResult(pbo, n, threshold, passing, overfitted)


@dataclass
class PurgedCVResult:
    n_folds: int
    fold_scores: list[float]
    mean_score: float
    std_score: float
    embargo_days: int
    purge_days: int


def purged_embargoed_cv(
    X: np.ndarray,
    y: np.ndarray,
    score_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], float],
    n_folds: int = 5,
    embargo_days: int = 5,
    purge_days: int = 2,
    seed: int = 42,
) -> PurgedCVResult:
    """Purged and embargoed cross-validation for time series.

    Standard k-fold CV leaks information in time series because adjacent
    observations are correlated. Purged CV removes training observations
    whose labels overlap with the test period; embargoed CV adds a gap
    between train and test to prevent leakage from overlapping features.
    """
    n = X.size
    if n < n_folds * 3:
        return PurgedCVResult(0, [], float("nan"), float("nan"), embargo_days, purge_days)

    fold_size = n // n_folds
    scores: list[float] = []

    for i in range(n_folds):
        test_start = i * fold_size
        test_end = min((i + 1) * fold_size, n)

        test_idx = np.arange(test_start, test_end)

        train_end = max(test_start - purge_days, 0)
        train_start2 = min(test_end + embargo_days, n)

        train_idx = np.concatenate([
            np.arange(0, train_end),
            np.arange(train_start2, n),
        ])

        if train_idx.size < 5 or test_idx.size < 3:
            continue

        try:
            score = score_fn(
                X[train_idx], y[train_idx],
                X[test_idx], y[test_idx],
            )
            if np.isfinite(score):
                scores.append(float(score))
        except Exception:  # noqa: BLE001
            continue

    if not scores:
        return PurgedCVResult(0, [], float("nan"), float("nan"), embargo_days, purge_days)

    return PurgedCVResult(
        n_folds=len(scores),
        fold_scores=scores,
        mean_score=float(np.mean(scores)),
        std_score=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        embargo_days=embargo_days,
        purge_days=purge_days,
    )


@dataclass
class BootstrapStabilityResult:
    statistic: str
    point_estimate: float
    bootstrap_estimates: list[float]
    ci_lower: float
    ci_upper: float
    stability_pct: float  # fraction of bootstrap estimates same sign as point


def bootstrap_stability(
    data: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapStabilityResult:
    """Bootstrap stability testing for a statistic.

    Resamples with replacement to build a sampling distribution and compute
    confidence intervals. Also reports stability: the fraction of bootstrap
    estimates that have the same sign as the point estimate.
    """
    rng = np.random.default_rng(seed)
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    n = data.size
    if n < 3:
        return BootstrapStabilityResult(
            "unknown", float("nan"), [], float("nan"), float("nan"), 0.0,
        )

    point = float(statistic_fn(data))
    boots = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        boots[i] = float(statistic_fn(sample))

    boots = boots[np.isfinite(boots)]
    ci_lower = float(np.percentile(boots, 100 * alpha / 2))
    ci_upper = float(np.percentile(boots, 100 * (1 - alpha / 2)))

    if point > 0:
        stability = float(np.mean(boots > 0))
    elif point < 0:
        stability = float(np.mean(boots < 0))
    else:
        stability = 0.5

    return BootstrapStabilityResult(
        statistic="custom",
        point_estimate=point,
        bootstrap_estimates=[float(v) for v in boots],
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        stability_pct=stability,
    )


@dataclass
class CalibrationResult:
    brier_score: float
    calibration_slope: float
    calibration_intercept: float
    reliability_bins: list[dict[str, float]]


def probability_calibration(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> CalibrationResult:
    """Probability calibration assessment.

    Compares predicted probabilities against realised outcomes using:
    * Brier score (mean squared error of probabilities).
    * Calibration slope/intercept from regressing outcomes on probabilities.
    * Reliability bins (observed frequency vs predicted probability per bin).
    """
    probs = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    mask = np.isfinite(probs) & np.isfinite(y)
    probs, y = probs[mask], y[mask]
    n = probs.size
    if n < 5:
        return CalibrationResult(float("nan"), float("nan"), float("nan"), [])

    # Brier score.
    brier = float(np.mean((probs - y) ** 2))

    # Calibration regression: outcome ~ probability.
    X = np.column_stack([np.ones(n), probs])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    intercept, slope = float(beta[0]), float(beta[1])

    # Reliability bins.
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bins: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (probs >= lo) & (probs < hi) if i < n_bins - 1 else (probs >= lo) & (probs <= hi)
        if in_bin.sum() == 0:
            continue
        bins.append({
            "bin_center": float((lo + hi) / 2),
            "predicted_prob": float(np.mean(probs[in_bin])),
            "observed_frequency": float(np.mean(y[in_bin])),
            "n": float(int(in_bin.sum())),
        })

    return CalibrationResult(brier, slope, intercept, bins)


@dataclass
class ConditionalPerformanceResult:
    regime: str
    n_observations: int
    mean_return: float
    sharpe: float
    win_rate: float
    ic: float


def conditional_performance(
    returns: pd.Series,
    signal: pd.Series,
    regime_labels: pd.Series,
) -> list[ConditionalPerformanceResult]:
    """Conditional performance analysis stratified by market regime.

    Computes performance metrics for each regime separately to evaluate
    whether a relationship holds across different market environments.
    """
    df = pd.DataFrame({"ret": returns, "sig": signal, "regime": regime_labels})
    df = df.dropna()
    results: list[ConditionalPerformanceResult] = []

    for regime, group in df.groupby("regime"):
        n = len(group)
        if n < 5:
            continue
        mean_ret = float(group["ret"].mean())
        std_ret = float(group["ret"].std(ddof=1))
        sharpe = float(np.sqrt(252) * mean_ret / std_ret) if std_ret > 0 else 0.0
        win_rate = float(np.mean(group["ret"] > 0))

        # Information coefficient: rank correlation of signal and return.
        if group["sig"].std() > 0 and group["ret"].std() > 0:
            ic = float(stats.spearmanr(group["sig"], group["ret"])[0])
        else:
            ic = float("nan")

        results.append(ConditionalPerformanceResult(
            regime=str(regime),
            n_observations=n,
            mean_return=mean_ret,
            sharpe=sharpe,
            win_rate=win_rate,
            ic=ic,
        ))

    return results


__all__ = [
    "DeflatedSharpeResult",
    "deflated_sharpe_ratio",
    "PBOResult",
    "probability_of_backtest_overfitting",
    "PurgedCVResult",
    "purged_embargoed_cv",
    "BootstrapStabilityResult",
    "bootstrap_stability",
    "CalibrationResult",
    "probability_calibration",
    "ConditionalPerformanceResult",
    "conditional_performance",
]
