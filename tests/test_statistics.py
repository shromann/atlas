"""Tests for the statistical experimentation engine (deterministic)."""

import numpy as np
import pytest

from atlas.statistics.tests import (
    adf_test,
    bootstrap_confidence_interval,
    cross_correlation,
    granger_causality,
    information_coefficient,
    lagged_regression,
    multiple_testing_adjustment,
    pearson_correlation,
    permutation_test,
)


def test_pearson_perfect_correlation():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    r = pearson_correlation(x, y)
    assert abs(r.statistic - 1.0) < 1e-9
    assert r.significant_at_05 is True


def test_pearson_no_correlation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = rng.normal(size=100)
    r = pearson_correlation(x, y)
    assert abs(r.statistic) < 0.5


def test_lagged_regression_recovers_coefficient():
    rng = np.random.default_rng(42)
    n = 500
    x = rng.normal(size=n)
    # y[t] = 0.5 * x[t-1] + noise
    noise = rng.normal(scale=0.1, size=n)
    y = np.empty(n)
    y[0] = noise[0]
    y[1:] = 0.5 * x[:-1] + noise[1:]
    res = lagged_regression(x, y, lag=1)
    assert abs(res.coef - 0.5) < 0.05
    assert res.significant_at_05 is True


def test_multiple_testing_bonferroni():
    p = [0.001, 0.04, 0.5, 0.9]
    adj, rejected = multiple_testing_adjustment(p, method="bonferroni")
    assert adj[0] == pytest.approx(0.004)
    assert rejected[0] is True
    assert rejected[2] is False


def test_multiple_testing_fdr_bh():
    p = [0.001, 0.02, 0.03, 0.9]
    adj, rejected = multiple_testing_adjustment(p, method="fdr_bh")
    assert len(adj) == 4
    assert len(rejected) == 4


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=5.0, scale=1.0, size=100)
    point, lower, upper = bootstrap_confidence_interval(np.mean, data, seed=7)
    assert lower < 5.0 < upper
    assert abs(point - 5.0) < 0.5


def test_permutation_test_independent():
    rng = np.random.default_rng(3)
    x = rng.normal(size=60)
    y = rng.normal(size=60)
    obs, pval = permutation_test(x, y, lambda a, b: np.mean(a) - np.mean(b), seed=3)
    assert pval > 0.05  # independent -> not significant


def test_information_coefficient():
    rng = np.random.default_rng(11)
    x = rng.normal(size=200)
    y = 0.3 * x + rng.normal(scale=0.5, size=200)
    ic = information_coefficient(x, y)
    assert ic.statistic > 0.2


def test_stationarity_adf_on_random_walk():
    rng = np.random.default_rng(99)
    rw = np.cumsum(rng.normal(size=500))
    res = adf_test(rw)
    # random walk is non-stationary -> p-value typically high
    assert np.isfinite(res.statistic)


def test_granger_wrapper_structure():
    rng = np.random.default_rng(5)
    x = rng.normal(size=100)
    y = rng.normal(size=100)
    g = granger_causality(x, y, max_lag=4)
    assert 0 <= g.max_lag == 4
    assert isinstance(g.p_values_by_lag, dict)


def test_cross_correlation_range():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    y = rng.normal(size=50)
    cc = cross_correlation(x, y, max_lag=3)
    assert set(cc.keys()) == {-3, -2, -1, 0, 1, 2, 3}
    for v in cc.values():
        assert -1.0 <= v <= 1.0 or np.isnan(v)
