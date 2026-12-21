import math

import numpy as np
import optuna
import pytest
import torch

from backtester.engine import CostModel
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.gradient import (
    SearchOutcome,
    TrialRecord,
    check_space,
    from_study,
    gradient_search,
    random_start,
    to_values,
    to_z,
)
from backtester.optimise.runner import SearchSettings, walk_forward
from backtester.optimise.search import EMACrossoverSpace, MACDSpace, make_space, optimise
from backtester.strategies import EMACrossover, MACDCrossover
from backtester.tracking.runs import search_from_logged
from tests.test_optimise import market_4h
from tests.test_rules import random_walk

optuna.logging.set_verbosity(optuna.logging.WARNING)


def trending(n=3000, seed=0):
    """A random walk with slow sine-shaped trends, which an EMA crossover can follow."""
    rng = np.random.default_rng(seed)
    drift = 0.0015 * np.sin(np.arange(n) / 120)
    from tests.test_rules import ohlc_market
    return ohlc_market(1.1 * np.exp(np.cumsum(drift + rng.normal(0, 0.002, n))))


# ---- the mapping ------------------------------------------------------------------

@pytest.mark.parametrize("space", [EMACrossoverSpace(), MACDSpace()], ids=lambda s: s.name)
def test_values_stay_in_range_and_round_trip(space):
    dims = space.dimensions()
    for z in (torch.full((len(dims),), -50.0), torch.full((len(dims),), 50.0),
              torch.randn(len(dims), dtype=torch.float64)):
        v = to_values(z.double(), dims)
        for d in dims:
            assert d.low - 1e-9 <= float(v[d.name]) <= d.high + 1e-9
    start = random_start(dims, np.random.default_rng(0))
    back = to_values(to_z(start, dims), dims)
    assert {k: float(x) for k, x in back.items()} == pytest.approx(start)


def test_random_starts_use_a_log_scale_where_the_space_does():
    dims = EMACrossoverSpace(slow_min=10, slow_max=1000).dimensions()
    rng = np.random.default_rng(1)
    slows = [random_start(dims, rng)["slow_period"] for _ in range(400)]
    assert 60 < np.median(slows) < 160          # log-even: median near sqrt(10 * 1000)


# ---- gradients reach the parameters --------------------------------------------------

@pytest.mark.parametrize("space", [EMACrossoverSpace(), MACDSpace()], ids=lambda s: s.name)
def test_soft_sharpe_has_a_gradient_for_every_dimension(space):
    m = random_walk(2000)
    dims = space.dimensions()
    z = to_z(random_start(dims, np.random.default_rng(3)), dims).requires_grad_(True)
    r = backtest_window(space.from_params(to_values(z, dims)), m, 600, 2000, CostModel(),
                        soft=True)
    (r.net.mean() / r.net.std()).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and (z.grad != 0).all()


def test_tensor_periods_build_the_same_strategy_as_floats():
    m = random_walk(1500)
    t = lambda v: torch.tensor(v, dtype=torch.float64, requires_grad=True)  # noqa: E731
    for a, b in ((EMACrossover(8.5, 30.2), EMACrossover(t(8.5), t(30.2))),
                 (MACDCrossover(12.0, 26.0, 9.0), MACDCrossover(t(12.0), t(26.0), t(9.0)))):
        torch.testing.assert_close(a.positions(m, soft=True).detach(),
                                   b.positions(m, soft=True).detach())
        assert a.describe() == b.describe() and a.warmup() == b.warmup()


# ---- the search -------------------------------------------------------------------

def test_gradient_search_improves_the_soft_sharpe_and_stays_in_the_space():
    m = trending()
    space = EMACrossoverSpace(slow_min=10, slow_max=150)
    out = gradient_search(space, m, (300, 3000), CostModel(), restarts=4, steps=40, seed=0,
                          min_trades=1)
    assert out.method == "gradient" and len(out.trials) == 4
    gains = [t.extra["soft_sharpe_end"] - t.extra["soft_sharpe_start"] for t in out.trials]
    assert np.mean(gains) > 0
    for t in out.trials:
        for d in space.dimensions():
            assert d.low <= t.params[d.name] <= d.high
    best = out.best
    assert best.value == max(t.value for t in out.complete)
    hard = backtest_window(space.from_params(best.params), m, 300, 3000, CostModel())
    from backtester.metrics import sharpe_ratio
    assert sharpe_ratio(hard.net.numpy(), hard.periods_per_year) == pytest.approx(best.value)


def test_gradient_search_is_reproducible():
    m = random_walk(2000)
    kw = dict(restarts=2, steps=5, seed=4, min_trades=1)
    a = gradient_search(MACDSpace(), m, (600, 2000), CostModel(), **kw)
    b = gradient_search(MACDSpace(), m, (600, 2000), CostModel(), **kw)
    assert [t.params for t in a.trials] == [t.params for t in b.trials]


def test_restarts_with_too_few_trades_are_dropped():
    out = gradient_search(EMACrossoverSpace(), random_walk(1500), (500, 1500), CostModel(),
                          restarts=2, steps=2, min_trades=100_000)
    assert out.complete == [] and all(t.value is None for t in out.trials)
    with pytest.raises(RuntimeError):
        _ = out.best


def test_rule_strategies_are_refused():
    for name in ("rsi_reversion", "bollinger_reversion", "donchian_breakout"):
        with pytest.raises(ValueError, match="optuna"):
            check_space(make_space(name))


def test_optuna_study_converts_to_the_same_outcome():
    m = random_walk(2000)
    study = optimise(EMACrossoverSpace(), m, (500, 2000), CostModel(), n_trials=8, seed=0,
                     min_trades=1)
    out = from_study(study)
    assert out.method == "optuna" and len(out.trials) == 8
    assert out.best_params == pytest.approx(study.best_params)
    assert out.best.value == pytest.approx(study.best_value)


def test_outcome_best_ignores_dropped_trials():
    out = SearchOutcome("gradient", [TrialRecord(0, {"a": 1.0}, None, 0),
                                     TrialRecord(1, {"a": 2.0}, 0.3, 20),
                                     TrialRecord(2, {"a": 3.0}, -0.1, 20)])
    assert out.best_params == {"a": 2.0}


# ---- walk-forward and logging ---------------------------------------------------

def test_walk_forward_by_gradient(tmp_path):
    settings = SearchSettings("gradient", restarts=2, steps=3)
    wf = walk_forward(market_4h(3), MACDSpace(slow_max=60, signal_max=20), CostModel(),
                      train_years=1, validate_years=0.5, seed=0, min_trades=1, random_runs=3,
                      search_settings=settings)
    assert wf.search.method == "gradient" and wf.n_trials == 2
    f = wf.folds[0]
    assert f.trials == 2 and math.isfinite(f.deflation["deflated_sharpe"])
    assert {"soft_sharpe_start", "soft_sharpe_end", "start_slow_period"} <= set(
        f.trials_table.columns)
    logged = {k: str(v) for k, v in settings.describe().items()}
    assert search_from_logged(logged) == settings
    assert search_from_logged({"n_trials": "50"}) == SearchSettings("optuna", n_trials=50)


def test_search_settings_reject_unknown_methods():
    with pytest.raises(ValueError):
        SearchSettings("grid")
