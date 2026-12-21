"""Parameter landscapes: Sharpe over a regular grid of parameters.

Optuna's samples cluster around whatever it found best, so they don't show
the shape of the surface. A regular grid does: an edge worth trusting sits
on a broad plateau, where nearby parameters do nearly as well, not on a
lone spike. Running the same grid on the validation window shows whether
the parameters that did well in training kept doing well afterwards.

The grid covers a search space's first two dimensions; any others are held
at the given (usually the chosen) values.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import polars as pl

from backtester.engine import CostModel, Market
from backtester.metrics import sharpe_ratio
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import Dim, SearchSpace, count_trades
from backtester.strategies.base import summarise


def grid_dims(space: SearchSpace) -> tuple[Dim, Dim]:
    dims = space.dimensions()
    if len(dims) < 2:
        raise ValueError("a landscape needs at least two searched parameters")
    return dims[0], dims[1]


def axis_values(dim: Dim, steps: int) -> np.ndarray:
    """``steps`` points across a dimension (log-spaced if it's searched that way)."""
    v = (np.geomspace if dim.log else np.linspace)(dim.low, dim.high, steps)
    return np.unique(np.round(v)) if dim.integer else v


def grid_axes(space: SearchSpace, steps: tuple[int, int] = (24, 16)) -> dict[str, np.ndarray]:
    x, y = grid_dims(space)
    return {x.name: axis_values(x, steps[0]), y.name: axis_values(y, steps[1])}


def parameter_grid(space: SearchSpace, market: Market, windows: dict[str, tuple[int, int]],
                   costs: CostModel | None = None, *, fixed: dict[str, Any] | None = None,
                   steps: tuple[int, int] = (24, 16)) -> pl.DataFrame:
    """Backtest every grid point on each window.

    Returns one row per point: the two grid parameters, ``label`` (the
    strategy's parameters as text) and, for each window name ``w``,
    ``w_sharpe`` and ``w_trades``. ``fixed`` supplies the other parameters.
    """
    axes = grid_axes(space, steps)
    (xn, xs), (yn, ys) = axes.items()
    rows = []
    for xv, yv in itertools.product(xs, ys):
        params = {**(fixed or {}), xn: float(xv), yn: float(yv)}
        strategy = space.from_params(params)
        row: dict[str, Any] = {xn: float(xv), yn: float(yv),
                               "label": summarise(strategy.describe())}
        for name, (a, b) in windows.items():
            r = backtest_window(strategy, market, a, b, costs)
            row[f"{name}_sharpe"] = sharpe_ratio(r.net.numpy(), r.periods_per_year)
            row[f"{name}_trades"] = count_trades(r.positions.numpy())
        rows.append(row)
    return pl.DataFrame(rows)


def _axes(grid: pl.DataFrame) -> tuple[str, str]:
    return grid.columns[0], grid.columns[1]


def axis_points(grid: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x, y = _axes(grid)
    return np.sort(grid[x].unique().to_numpy()), np.sort(grid[y].unique().to_numpy())


def nearest_cell(grid: pl.DataFrame, params: dict[str, float],
                 log_x: bool = True) -> tuple[int, int]:
    """(x index, y index) of the grid point nearest ``params``."""
    x, y = _axes(grid)
    xs, ys = axis_points(grid)
    if log_x:
        i = int(np.argmin(np.abs(np.log(xs) - math.log(params[x]))))
    else:
        i = int(np.argmin(np.abs(xs - params[x])))
    j = int(np.argmin(np.abs(ys - params[y])))
    return i, j


def grid_matrix(grid: pl.DataFrame, column: str) -> np.ndarray:
    """``column`` as an (x, y) matrix, axes in ascending order."""
    x, y = _axes(grid)
    g = grid.sort(x, y)
    return g[column].to_numpy().reshape(g[x].n_unique(), -1)


def sharpe_matrix(grid: pl.DataFrame, column: str) -> np.ndarray:
    return grid_matrix(grid, column).astype(float)


def neighbourhood_sharpe(grid: pl.DataFrame, column: str, params: dict[str, float],
                         radius: int = 1, log_x: bool = True) -> float:
    """Mean of ``column`` over the grid cells within ``radius`` steps of ``params``.

    Close to the chosen Sharpe: a plateau. Far below it: a spike.
    """
    z = sharpe_matrix(grid, column)
    i, j = nearest_cell(grid, params, log_x)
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
