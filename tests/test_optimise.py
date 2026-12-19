import math

import numpy as np
import optuna
import polars as pl
import pytest
import torch

from backtester.engine import CostModel, run_backtest, trade_log
from backtester.optimise.baselines import random_entry_baseline
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.runner import walk_forward
from backtester.optimise.search import EMACrossoverSpace, optimise
from backtester.strategies import EMACrossover
from backtester.strategies.random_entry import random_entry_positions
from tests.test_engine import make_market, trending

optuna.logging.set_verbosity(optuna.logging.WARNING)


def market_4h(years: float, seed: int = 1):
    n = int(years * 365.25 * 6)
    rng = np.random.default_rng(seed)
    path = 1.1 * np.exp(np.cumsum(0.00002 + rng.normal(0, 0.002, n)))
    return make_market(path.tolist(), spread=0.0001, start="2015-01-05T00:00", step_hours=4)


# ---- search space -------------------------------------------------------------

def test_space_always_builds_fast_below_slow():
    space = EMACrossoverSpace(slow_min=10, slow_max=200)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(50):
        trial = study.ask()
        s = space.build(trial)
        d = s.describe()
        assert 10 <= d["slow_period"] <= 200 + 1e-6
        assert d["fast_period"] < d["slow_period"]
        study.tell(trial, 0.0)


def test_space_rebuilds_from_params():
    space = EMACrossoverSpace(long_only=True)
    s = space.from_params({"slow_period": 50.0, "fast_ratio": 0.2})
    assert s.describe()["fast_period"] == pytest.approx(10.0, abs=1e-3)
    assert s.long_only


def test_space_max_lookback():
    assert EMACrossoverSpace(slow_max=150).max_lookback() == 150


# ---- optimise -----------------------------------------------------------------

def test_optimise_is_deterministic_and_counts_trials():
    m = market_4h(2)
    space = EMACrossoverSpace(slow_min=10, slow_max=100)
    a = optimise(space, m, (0, 3000), CostModel(), n_trials=15, seed=7, min_trades=1)
    b = optimise(space, m, (0, 3000), CostModel(), n_trials=15, seed=7, min_trades=1)
    assert len(a.trials) == 15
    assert a.best_params == b.best_params
    assert math.isfinite(a.best_value)


def test_trials_with_too_few_trades_are_pruned():
    m = market_4h(2)
    space = EMACrossoverSpace(slow_min=10, slow_max=100)
    study = optimise(space, m, (0, 3000), CostModel(), n_trials=10, seed=0, min_trades=10_000)
    states = {t.state for t in study.trials}
    assert states == {optuna.trial.TrialState.PRUNED}


def test_best_value_is_the_training_sharpe():
    m = market_4h(2)
    space = EMACrossoverSpace(slow_min=10, slow_max=100)
    study = optimise(space, m, (500, 3000), CostModel(), n_trials=5, seed=1, min_trades=1)
    s = space.from_params(study.best_params)
    net = backtest_window(s, m, 500, 3000, CostModel()).net.numpy()
    ppy = m.window(500, 3002).periods_per_year()
    assert study.best_value == pytest.approx(net.mean() / net.std(ddof=1) * math.sqrt(ppy))


# ---- random-entry baseline ----------------------------------------------------

def reference_trades(long_only: bool):
    m = trending(2000, noise=0.002, seed=3)
    s = EMACrossover(5, 20, long_only=long_only)
    r = backtest_window(s, m, 100, 1900, CostModel())
    return m, r, trade_log(r)


@pytest.mark.parametrize("long_only", [False, True])
def test_random_entries_match_trade_count_and_durations(long_only):
    m, r, trades = reference_trades(long_only)
    n = r.positions.shape[0]
    rng = np.random.default_rng(0)
    pos = random_entry_positions(trades, n, rng)
    assert pos.shape == (n,)
    assert set(pos.unique().tolist()) <= {-1.0, 0.0, 1.0}
    rand = trade_log(run_backtest(m.window(100, 100 + n + 2),
                                  torch.cat([pos, torch.zeros(2, dtype=pos.dtype)])))
    assert rand.height == trades.height
    assert sorted(rand["bars"].to_list()) == sorted(trades["bars"].to_list())
    if long_only:
        assert set(rand["direction"]) == {"long"}


def test_random_entries_vary_with_seed():
    _, r, trades = reference_trades(False)
    n = r.positions.shape[0]
    a = random_entry_positions(trades, n, np.random.default_rng(1))
    b = random_entry_positions(trades, n, np.random.default_rng(2))
    assert not torch.equal(a, b)


def test_random_entries_with_no_trades_are_flat():
    empty = pl.DataFrame(schema={"direction": pl.String, "bars": pl.Int64})
    pos = random_entry_positions(empty, 50, np.random.default_rng(0))
    assert (pos == 0).all()


def test_random_baseline_summary():
    m, r, trades = reference_trades(False)
    out = random_entry_baseline(m, 100, 1900, r, CostModel(), runs=30, seed=0)
    assert out["random_runs"] == 30
    assert out["random_sharpe_p05"] <= out["random_sharpe_median"] <= out["random_sharpe_p95"]
    assert 0.0 <= out["strategy_percentile"] <= 1.0


# ---- walk-forward runner -------------------------------------------------------

def test_walk_forward_end_to_end():
    m = market_4h(4)
    space = EMACrossoverSpace(slow_min=10, slow_max=60)
    wf = walk_forward(m, space, CostModel(), train_years=1.5, validate_years=0.5,
                      n_trials=8, seed=0, min_trades=1, random_runs=10)
    assert len(wf.folds) == 4
    assert wf.gap_bars == 60  # defaults to the longest lookback in the space
    # the out-of-sample record is exactly the validation windows, stitched
    total = sum(f.validate_result.net.shape[0] for f in wf.folds)
    assert wf.oos.net.shape[0] == total
    assert np.all(np.diff(wf.oos.entry_times.astype("int64")) > 0)
    for f in wf.folds:
        assert f.trials == 8
        assert f.params["fast_period"] < f.params["slow_period"] <= 60 + 1e-6
        assert set(f.validate) >= {"sharpe", "total_return", "trades"}
        assert "strategy_percentile" in f.random
    assert "sharpe" in wf.oos_summary and "sharpe" in wf.buy_hold_oos_summary


def test_walk_forward_is_reproducible():
    m = market_4h(3)
    space = EMACrossoverSpace(slow_min=10, slow_max=40)
    kw = dict(train_years=1, validate_years=0.5, n_trials=5, seed=3, min_trades=1,
              random_runs=5)
    a = walk_forward(m, space, CostModel(), **kw)
    b = walk_forward(m, space, CostModel(), **kw)
    assert [f.params for f in a.folds] == [f.params for f in b.folds]
    torch.testing.assert_close(a.oos.net, b.oos.net)
