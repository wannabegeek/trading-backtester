import math
from statistics import NormalDist

import numpy as np
import pytest

from backtester.metrics.deflated import (
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
    psr,
    return_moments,
)


def test_moments_of_normal_returns():
    x = np.random.default_rng(0).normal(0.001, 0.01, 200_000)
    m = return_moments(x)
    assert m["sharpe"] == pytest.approx(0.1, abs=0.01)
    assert m["skew"] == pytest.approx(0.0, abs=0.03)
    assert m["kurtosis"] == pytest.approx(3.0, abs=0.05)
    assert m["n"] == 200_000


def test_moments_undefined_for_flat_returns():
    assert math.isnan(return_moments(np.zeros(50))["sharpe"])
    assert math.isnan(psr(np.zeros(50)))


def test_psr_matches_the_normal_case_formula():
    # skew 0, kurtosis 3: PSR(0) = Phi(SR sqrt(n-1) / sqrt(1 + SR^2 / 2))
    sr, n = 0.05, 1000
    want = NormalDist().cdf(sr * math.sqrt(n - 1) / math.sqrt(1 + sr ** 2 / 2))
    assert probabilistic_sharpe(sr, 0.0, n, 0.0, 3.0) == pytest.approx(want)


def test_psr_penalises_negative_skew_and_fat_tails():
    base = probabilistic_sharpe(0.05, 0.0, 1000, 0.0, 3.0)
    assert probabilistic_sharpe(0.05, 0.0, 1000, -2.0, 3.0) < base
    assert probabilistic_sharpe(0.05, 0.0, 1000, 0.0, 20.0) < base


def test_psr_is_a_half_at_the_benchmark_and_grows_with_length():
    assert probabilistic_sharpe(0.05, 0.05, 500, 0.0, 3.0) == pytest.approx(0.5)
    assert (probabilistic_sharpe(0.05, 0.0, 2000, 0.0, 3.0)
            > probabilistic_sharpe(0.05, 0.0, 200, 0.0, 3.0))


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(1)
    n, var = 100, 0.25
    sims = rng.normal(0, math.sqrt(var), (20_000, n)).max(axis=1).mean()
    assert expected_max_sharpe(n, var) == pytest.approx(sims, rel=0.03)


def test_expected_max_sharpe_edge_cases():
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(100, 0.0) == 0.0
    assert expected_max_sharpe(1000, 1.0) > expected_max_sharpe(10, 1.0)


def test_deflation_flags_the_best_of_many_noise_strategies():
    # 200 strategies of pure noise: the best looks good on its own (high PSR)
    # but the deflated Sharpe sees through it.
    rng = np.random.default_rng(2)
    ppy, n = 1500, 3000
    returns = rng.normal(0, 0.003, (200, n))
    sharpes = returns.mean(axis=1) / returns.std(axis=1, ddof=1) * math.sqrt(ppy)
    best = returns[np.argmax(sharpes)]
    d = deflated_sharpe(best, ppy, sharpes.tolist())
    assert psr(best) > 0.95
    # the best of N noise draws sits near the expected maximum: about a coin flip
    assert d["deflated_sharpe"] < 0.8
    assert d["expected_max_sharpe"] > 0
    assert d["trials"] == 200
    assert d["sharpe"] == pytest.approx(sharpes.max())


def test_deflation_keeps_a_real_edge():
    rng = np.random.default_rng(3)
    ppy, n = 1500, 6000
    noise = rng.normal(0, 0.003, (50, n))
    sharpes = list(noise.mean(axis=1) / noise.std(axis=1, ddof=1) * math.sqrt(ppy))
    real = rng.normal(0.0003, 0.003, n)  # annualised Sharpe about 3.9
    d = deflated_sharpe(real, ppy, sharpes + [float(real.mean() / real.std(ddof=1)
                                                   * math.sqrt(ppy))])
    assert d["deflated_sharpe"] > 0.99


def test_pruned_trials_count_towards_n():
    x = np.random.default_rng(4).normal(0.0002, 0.003, 3000)
    few = deflated_sharpe(x, 1500, [0.5, -0.3, 0.1, 0.8])
    many = deflated_sharpe(x, 1500, [0.5, -0.3, 0.1, 0.8], n_trials=100)
    assert many["expected_max_sharpe"] > few["expected_max_sharpe"]
    assert many["deflated_sharpe"] < few["deflated_sharpe"]
