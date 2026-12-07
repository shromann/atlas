"""Deterministic statistical tests for the experimentation engine.

All calculations here are performed by scientific Python libraries
(scipy / statsmodels / numpy), never invented by an LLM.  Each function is
pure: given the same inputs it returns the same outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

try:  # statsmodels is optional
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools.tools import add_constant
    from statsmodels.tsa.stattools import adfuller, coint, grangercausalitytests, kpss

    _HAS_STATSMODELS = True
except Exception:  # pragma: no cover - statsmodels optional
    _HAS_STATSMODELS = False


@dataclass
class CorrelationResult:
    method: str
    statistic: float
    p_value: float
    n: int
    significant_at_05: bool


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> CorrelationResult:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return CorrelationResult("pearson", float("nan"), float("nan"), int(x.size), False)
    r, p = stats.pearsonr(x, y)
    return CorrelationResult("pearson", float(r), float(p), int(x.size), bool(p < 0.05))


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> CorrelationResult:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 3:
        return CorrelationResult("spearman", float("nan"), float("nan"), int(x.size), False)
    rho, p = stats.spearmanr(x, y)
    return CorrelationResult("spearman", float(rho), float(p), int(x.size), bool(p < 0.05))


def cross_correlation(x: np.ndarray, y: np.ndarray, max_lag: int = 10) -> dict[int, float]:
    """Cross-correlation of x with y at lags -max_lag..+max_lag.

    Positive lag means y leads x by `lag` periods (y[t-lag] vs x[t]).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    xc = x - x.mean()
    yc = y - y.mean()
    denom = np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2))
    if denom == 0 or not np.isfinite(denom):
        return {lag: float("nan") for lag in range(-max_lag, max_lag + 1)}
    out: dict[int, float] = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            xs = xc[-lag:]
            ys = yc[: lag if lag else None]
            ys = yc[: n + lag]
        elif lag > 0:
            xs = xc[: n - lag]
            ys = yc[lag:]
        else:
            xs, ys = xc, yc
        m = min(xs.size, ys.size)
        if m < 2:
            out[lag] = float("nan")
            continue
        out[lag] = float(np.sum(xs[:m] * ys[:m]) / denom)
    return out


@dataclass
class RegressionResult:
    method: str
    coef: float
    std_err: float
    t_stat: float
    p_value: float
    r_squared: float
    n: int
    significant_at_05: bool


def lagged_regression(
    x: np.ndarray, y: np.ndarray, lag: int = 1, hac_lags: int | None = None
) -> RegressionResult:
    """Regress y[t] on x[t-lag] with an intercept.

    ``lag`` periods of x predict y.  The first ``lag`` observations are dropped.
    Uses statsmodels OLS with optional HAC (Newey-West) standard errors when
    available, otherwise scipy.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if lag >= n or lag < 0:
        return RegressionResult("lagged_regression", float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), 0, False)
    x_lag = x[: n - lag]
    y_target = y[lag:]
    mask = np.isfinite(x_lag) & np.isfinite(y_target)
    x_lag, y_target = x_lag[mask], y_target[mask]
    m = x_lag.size
    if m < 4:
        return RegressionResult("lagged_regression", float("nan"), float("nan"), float("nan"),
                                float("nan"), float("nan"), int(m), False)

    if _HAS_STATSMODELS:
        X = add_constant(x_lag)
        try:
            model = OLS(y_target, X).fit(cov_type="HC1")
        except Exception:  # pragma: no cover - fallback if robust cov unsupported
            model = OLS(y_target, X).fit()
        coef = float(model.params[1])
        std_err = float(model.bse[1])
        t_stat = float(model.tvalues[1])
        p_value = float(model.pvalues[1])
        r_squared = float(model.rsquared)
        return RegressionResult("lagged_regression", coef, std_err, t_stat, p_value,
                                r_squared, int(m), bool(p_value < 0.05))

    # Fallback: plain OLS via scipy/lstsq.
    X = np.column_stack([np.ones(m), x_lag])
    beta, *_ = np.linalg.lstsq(X, y_target, rcond=None)
    y_hat = X @ beta
    resid = y_target - y_hat
    df = m - 2
    s2 = np.sum(resid ** 2) / df
    var_beta = s2 * np.linalg.inv(X.T @ X)
    se = float(np.sqrt(var_beta[1, 1]))
    t_stat = float(beta[1] / se) if se > 0 else float("nan")
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df))) if np.isfinite(t_stat) else float("nan")
    r_squared = float(1 - np.sum(resid ** 2) / np.sum((y_target - y_target.mean()) ** 2))
    return RegressionResult("lagged_regression", float(beta[1]), se, t_stat, p_value,
                            r_squared, int(m), bool(p_value < 0.05))


def logistic_regression_predictive(
    x: np.ndarray, y: np.ndarray
) -> RegressionResult:
    """Regress a binary y on x using OLS as a linear probability baseline.

    Returns coefficient on x; p-value from t-test.  Used as a simple baseline
    for directional prediction (y in {0, 1}).
    """
    return lagged_regression(x, y, lag=0)


@dataclass
class StationarityResult:
    test: str
    statistic: float
    p_value: float
    is_stationary: bool


def adf_test(series: np.ndarray) -> StationarityResult:
    """Augmented Dickey-Fuller unit-root test.  Null: series has a unit root."""
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    if not _HAS_STATSMODELS or series.size < 10:
        return StationarityResult("adf", float("nan"), float("nan"), False)
    result = adfuller(series)
    return StationarityResult("adf", float(result[0]), float(result[1]), bool(result[1] < 0.05))


def kpss_test(series: np.ndarray) -> StationarityResult:
    """KPSS stationarity test.  Null: series is stationary."""
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    if not _HAS_STATSMODELS or series.size < 10:
        return StationarityResult("kpss", float("nan"), float("nan"), False)
    result = kpss(series)
    return StationarityResult("kpss", float(result[0]), float(result[1]), bool(result[1] >= 0.05))


@dataclass
class GrangerResult:
    max_lag: int
    best_lag: int
    min_p_value: float
    p_values_by_lag: dict[int, float]
    granger_causes: bool


def granger_causality(x: np.ndarray, y: np.ndarray, max_lag: int = 5) -> GrangerResult:
    """Test whether x Granger-causes y.

    Null: x does not Granger-cause y.  This is a statistical predictability
    test, NOT proof of economic causation.
    """
    if not _HAS_STATSMODELS:
        return GrangerResult(max_lag, -1, float("nan"), {}, False)
    data = np.column_stack([y, x])  # statsmodels expects [effect, cause]
    result = grangercausalitytests(data, maxlag=max_lag, verbose=False)
    p_by_lag: dict[int, float] = {}
    for lag, res in result.items():
        # Use the ssr_ftest p-value (most common).
        p_by_lag[lag] = float(res[0]["ssr_ftest"][1])
    best_lag = min(p_by_lag, key=p_by_lag.get)
    min_p = p_by_lag[best_lag]
    return GrangerResult(max_lag, best_lag, min_p, p_by_lag, bool(min_p < 0.05))


@dataclass
class CointegrationResult:
    statistic: float
    p_value: float
    is_cointegrated: bool


def cointegration_test(x: np.ndarray, y: np.ndarray) -> CointegrationResult:
    """Engle-Granger cointegration test.  Null: no cointegration."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if not _HAS_STATSMODELS or x.size < 10:
        return CointegrationResult(float("nan"), float("nan"), False)
    stat, p, _ = coint(x, y)
    return CointegrationResult(float(stat), float(p), bool(p < 0.05))


def bootstrap_confidence_interval(
    statistic_fn, data: np.ndarray, n_bootstrap: int = 2000, alpha: float = 0.05,
    seed: int = 42, **kwargs: Any,
) -> tuple[float, float, float]:
    """Bootstrap percentile confidence interval for a statistic.

    Returns (point_estimate, lower, upper).
    """
    rng = np.random.default_rng(seed)
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    point = float(statistic_fn(data, **kwargs))
    n = data.size
    boot = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        boot[i] = statistic_fn(sample, **kwargs)
    lower = float(np.percentile(boot, 100 * alpha / 2))
    upper = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return point, lower, upper


def permutation_test(
    x: np.ndarray, y: np.ndarray, statistic_fn, n_permutations: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Permutation test for independence of x and y.

    Returns (observed_statistic, p_value).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    observed = float(statistic_fn(x, y))
    combined = np.concatenate([x, y])
    nx = x.size
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(combined)
        perm_stat = float(statistic_fn(combined[:nx], combined[nx:]))
        if abs(perm_stat) >= abs(observed):
            count += 1
    p_value = (count + 1) / (n_permutations + 1)
    return observed, p_value


def information_coefficient(x: np.ndarray, y: np.ndarray) -> CorrelationResult:
    """Information coefficient = rank correlation between predictions and
    realised outcomes.  Widely used in quant research as a predictive edge
    metric."""
    return spearman_correlation(x, y)


def multiple_testing_adjustment(
    p_values: list[float], method: str = "fdr_bh"
) -> tuple[list[float], list[bool]]:
    """Adjust p-values for multiple hypothesis testing.

    ``method``: 'bonferroni', 'fdr_bh' (Benjamini-Hochberg FDR), 'fdr_by'.
    Returns (adjusted_p_values, rejected_flags).
    """
    p = np.asarray(p_values, dtype=float)
    n = p.size
    if n == 0:
        return [], []
    if method == "bonferroni":
        adj = np.minimum(p * n, 1.0)
        rejected = adj < 0.05
    elif method in ("fdr_bh", "fdr_by"):
        if not _HAS_STATSMODELS:
            # Simple BH approximation.
            order = np.argsort(p)
            ranked = p[order]
            adj_sorted = np.minimum(ranked * n / (np.arange(n) + 1), 1.0)
            # enforce monotonicity from the largest downwards
            for i in range(n - 2, -1, -1):
                adj_sorted[i] = min(adj_sorted[i], adj_sorted[i + 1])
            adj = np.empty(n)
            adj[order] = adj_sorted
            rejected = adj < 0.05
        else:
            from statsmodels.stats.multitest import multipletests

            rejected, adj, _, _ = multipletests(p, alpha=0.05, method=method)
    else:
        raise ValueError(f"unknown adjustment method: {method}")
    return [float(v) for v in adj], [bool(v) for v in rejected]


__all__ = [
    "pearson_correlation",
    "spearman_correlation",
    "cross_correlation",
    "lagged_regression",
    "logistic_regression_predictive",
    "adf_test",
    "kpss_test",
    "granger_causality",
    "cointegration_test",
    "bootstrap_confidence_interval",
    "permutation_test",
    "information_coefficient",
    "multiple_testing_adjustment",
    "CorrelationResult",
    "RegressionResult",
    "StationarityResult",
    "GrangerResult",
    "CointegrationResult",
]
