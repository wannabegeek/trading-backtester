"""Probabilistic and deflated Sharpe ratios (Bailey & Lopez de Prado, 2012 and 2014).

A Sharpe ratio measured on a finite, non-normal sample is an estimate, and
the best of many tried parameter sets is biased upwards: try enough and one
looks good by luck. These functions put numbers on both.

* ``probabilistic_sharpe``: the probability that the true Sharpe ratio
  exceeds a benchmark, given the sample length, skew and kurtosis.

      PSR(SR*) = Phi( (SR - SR*) sqrt(n - 1) / sqrt(1 - g3 SR + (g4 - 1)/4 SR^2) )

  with SR per period (not annualised), g3 the skew and g4 the (non-excess)
  kurtosis of the per-period returns.

* ``expected_max_sharpe``: the Sharpe ratio the best of N independent trials
  would show by luck alone, when every true Sharpe is zero and the trials'
  Sharpes vary with variance V:

      SR0 = sqrt(V) ((1 - g) Phi^-1(1 - 1/N) + g Phi^-1(1 - 1/(N e))),  g = 0.5772...

* ``deflated_sharpe``: PSR against SR0, i.e. the probability that the chosen
  strategy's true Sharpe beats what the search would have found by luck.

Trials from a guided search (Optuna's TPE) are correlated, so N overstates
the number of independent tries; the variance of their Sharpes, though, is
smaller than for independent ones. Counting every trial, pruned ones
included, keeps the test on the cautious side.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def return_moments(net: np.ndarray) -> dict[str, float]:
    """Per-period Sharpe, skew, (non-excess) kurtosis and count of ``net``."""
    x = np.asarray(net, dtype=float)
    n = x.size
    nan = float("nan")
    if n < 2:
        return {"sharpe": nan, "skew": nan, "kurtosis": nan, "n": float(n)}
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    d = x - mean
    m2 = float(np.mean(d ** 2))
    if sd == 0 or m2 == 0:
        return {"sharpe": nan, "skew": nan, "kurtosis": nan, "n": float(n)}
    return {"sharpe": mean / sd, "skew": float(np.mean(d ** 3)) / m2 ** 1.5,
            "kurtosis": float(np.mean(d ** 4)) / m2 ** 2, "n": float(n)}


def probabilistic_sharpe(sharpe: float, benchmark: float, n: float, skew: float,
                         kurtosis: float) -> float:
    """P(true Sharpe > benchmark). Sharpe and benchmark are per period."""
    if not all(math.isfinite(v) for v in (sharpe, benchmark, skew, kurtosis)) or n < 2:
        return float("nan")
    denom = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2
    if denom <= 0:
        return float("nan")
    return _N.cdf((sharpe - benchmark) * math.sqrt(n - 1) / math.sqrt(denom))


def psr(net: np.ndarray, benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe of ``net`` > benchmark)."""
    m = return_moments(net)
    return probabilistic_sharpe(m["sharpe"], benchmark, m["n"], m["skew"], m["kurtosis"])


def expected_max_sharpe(n_trials: int, variance: float) -> float:
    """Expected best Sharpe of ``n_trials`` zero-skill trials whose Sharpes have
    ``variance`` (in whatever units the variance is in, e.g. annualised)."""
    if n_trials <= 1 or not variance > 0:
        return 0.0
    z = _N.inv_cdf
    return math.sqrt(variance) * ((1 - EULER_GAMMA) * z(1 - 1 / n_trials)
                                  + EULER_GAMMA * z(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(net: np.ndarray, periods_per_year: float, trial_sharpes: list[float],
                    n_trials: int | None = None) -> dict[str, float]:
    """Deflate the Sharpe of ``net`` (the chosen trial's returns) for the search.

    ``trial_sharpes``: annualised Sharpes of the trials that produced a value;
    ``n_trials``: how many were tried in all (default: len(trial_sharpes)).
    Returns the annualised Sharpe, the expected best-by-luck Sharpe (annualised),
    the trial count and the deflated Sharpe ratio (a probability).
    """
    vals = np.asarray([s for s in trial_sharpes if math.isfinite(s)], dtype=float)
    n = len(trial_sharpes) if n_trials is None else n_trials
    var = float(vals.var(ddof=1)) if vals.size > 1 else 0.0
    sr0_annual = expected_max_sharpe(n, var)
    root = math.sqrt(periods_per_year)
    m = return_moments(net)
    return {
        "sharpe": m["sharpe"] * root,
        "expected_max_sharpe": sr0_annual,
        "trials": float(n),
        "deflated_sharpe": probabilistic_sharpe(m["sharpe"], sr0_annual / root, m["n"],
                                                m["skew"], m["kurtosis"]),
    }
