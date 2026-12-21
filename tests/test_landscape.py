import math

import numpy as np
import polars as pl
import pytest

from backtester.engine import CostModel
from backtester.metrics import sharpe_ratio
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.landscape import (
    grid_axes,
    nearest_cell,
    neighbourhood_sharpe,
    parameter_grid,
    rank_correlation,
    sharpe_matrix,
)
from backtester.optimise.search import EMACrossoverSpace
from tests.test_optimise import market_4h

SPACE = EMACrossoverSpace(slow_min=10, slow_max=80)


def test_grid_axes_follow_the_search_space():
    ax = grid_axes(SPACE, (5, 4))
    assert ax["slow_period"][0] == pytest.approx(10) and ax["slow_period"][-1] == pytest.approx(80)
    assert np.allclose(np.diff(np.log(ax["slow_period"])), np.log(8) / 4)  # log spaced
    assert ax["fast_ratio"].tolist() == pytest.approx(np.linspace(0.1, 0.8, 4).tolist())


@pytest.fixture(scope="module")
def grid():
    m = market_4h(2)
    return m, parameter_grid(SPACE, m, {"train": (100, 1500), "validate": (1600, 2500)},
                             CostModel(), steps=(5, 4))


def test_grid_backtests_every_point_on_every_window(grid):
    m, g = grid
    assert g.height == 20
    assert {"train_sharpe", "train_trades", "validate_sharpe", "validate_trades"} <= set(g.columns)
    row = g.row(7, named=True)
    s = SPACE.from_params(row)
    assert row["label"].startswith("fast ")
    r = backtest_window(s, m, 1600, 2500, CostModel())
    assert row["validate_sharpe"] == pytest.approx(sharpe_ratio(r.net.numpy(),
                                                                r.periods_per_year))


def test_matrix_and_nearest_cell(grid):
    _, g = grid
    z = sharpe_matrix(g, "train_sharpe")
    assert z.shape == (5, 4)
    slows = np.sort(g["slow_period"].unique().to_numpy())
    i, j = nearest_cell(g, {"slow_period": slows[3] * 1.05, "fast_ratio": 0.12})
    assert (i, j) == (3, 0)


def test_neighbourhood_tells_a_spike_from_a_plateau():
    slows, ratios = np.geomspace(10, 100, 5), np.linspace(0.1, 0.8, 5)
    rows = [{"slow_period": s, "fast_ratio": r, "x_sharpe": 0.0} for s in slows for r in ratios]
    g = pl.DataFrame(rows)
    spike = g.with_columns(pl.when((pl.col("slow_period") == slows[2])
                                   & (pl.col("fast_ratio") == ratios[2]))
                           .then(2.0).otherwise(0.0).alias("x_sharpe"))
    plateau = g.with_columns(pl.lit(2.0).alias("x_sharpe"))
    at = {"slow_period": slows[2], "fast_ratio": ratios[2]}
    assert neighbourhood_sharpe(spike, "x_sharpe", at) == pytest.approx(2 / 9)
    assert neighbourhood_sharpe(plateau, "x_sharpe", at) == pytest.approx(2.0)


def test_rank_correlation():
    g = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0],
                      "c": [4.0, 3.0, 2.0, 1.0]})
    assert rank_correlation(g, "a", "b") == pytest.approx(1.0)
    assert rank_correlation(g, "a", "c") == pytest.approx(-1.0)
    assert math.isnan(rank_correlation(g.head(2), "a", "b"))
