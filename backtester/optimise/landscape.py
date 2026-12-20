"""Parameter landscapes: Sharpe over a regular grid of parameters.

Optuna's samples cluster around whatever it found best, so they don't show
the shape of the surface. A regular grid does: an edge worth trusting sits
on a broad plateau, where nearby parameters do nearly as well, not on a
lone spike. Running the same grid on the validation window shows whether
the parameters that did well in training kept doing well afterwards.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import polars as pl

from backtester.engine import CostModel, Market
from backtester.metrics import sharpe_ratio
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import EMACrossoverSpace, count_trades


def grid_axes(space: EMACrossoverSpace, slow_steps: int = 24,
              ratio_steps: int = 16) -> dict[str, np.ndarray]:
    """Slow period on a log scale, fast ratio on a linear one, as in the search."""
    return {"slow_period": np.geomspace(space.slow_min, space.slow_max, slow_steps),
            "fast_ratio": np.linspace(space.fast_ratio_min, space.fast_ratio_max, ratio_steps)}


def parameter_grid(space: EMACrossoverSpace, market: Market,
                   windows: dict[str, tuple[int, int]], costs: CostModel | None = None, *,
                   slow_steps: int = 24, ratio_steps: int = 16) -> pl.DataFrame:
    """Backtest every grid point on each window.

    Returns one row per point: slow_period, fast_ratio, fast_period, and for each
    window name ``w``: ``w_sharpe`` and ``w_trades``.
    """
    axes = grid_axes(space, slow_steps, ratio_steps)
    rows = []
    for slow, ratio in itertools.product(axes["slow_period"], axes["fast_ratio"]):
        params = {"slow_period": float(slow), "fast_ratio": float(ratio)}
        strategy = space.from_params(params)
        row = {**params, "fast_period": float(strategy.describe()["fast_period"])}
        for name, (a, b) in windows.items():
            r = backtest_window(strategy, market, a, b, costs)
            row[f"{name}_sharpe"] = sharpe_ratio(r.net.numpy(), r.periods_per_year)
            row[f"{name}_trades"] = count_trades(r.positions.numpy())
        rows.append(row)
    return pl.DataFrame(rows)


def nearest_cell(grid: pl.DataFrame, params: dict[str, float]) -> tuple[int, int]:
    """(slow index, ratio index) of the grid point nearest ``params`` (log scale for slow)."""
    slows = np.sort(grid["slow_period"].unique().to_numpy())
    ratios = np.sort(grid["fast_ratio"].unique().to_numpy())
    i = int(np.argmin(np.abs(np.log(slows) - math.log(params["slow_period"]))))
    j = int(np.argmin(np.abs(ratios - params["fast_ratio"])))
    return i, j


def sharpe_matrix(grid: pl.DataFrame, column: str) -> np.ndarray:
    """``column`` as a (slow, ratio) matrix, axes in ascending order."""
    g = grid.sort("slow_period", "fast_ratio")
    n_slow = g["slow_period"].n_unique()
    return g[column].to_numpy().astype(float).reshape(n_slow, -1)


def neighbourhood_sharpe(grid: pl.DataFrame, column: str, params: dict[str, float],
                         radius: int = 1) -> float:
    """Mean of ``column`` over the grid cells within ``radius`` steps of ``params``.

    Close to the chosen Sharpe: a plateau. Far below it: a spike.
    """
    z = sharpe_matrix(grid, column)
    i, j = nearest_cell(grid, params)
    block = z[max(0, i - radius):i + radius + 1, max(0, j - radius):j + radius + 1]
    vals = block[np.isfinite(block)]
    return float(vals.mean()) if vals.size else float("nan")


def rank_correlation(grid: pl.DataFrame, a: str, b: str) -> float:
    """Spearman correlation of two columns over the grid: do the parameters that
    ranked well on one window rank well on the other?"""
    g = grid.select(a, b).drop_nans().drop_nulls()
    if g.height < 3:
        return float("nan")
    v = g.select(pl.corr(a, b, method="spearman")).item()
    return float(v) if v is not None else float("nan")
