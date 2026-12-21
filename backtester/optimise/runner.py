"""Walk-forward optimisation: re-tune on every fold, judge on the next window.

For each fold, Optuna tunes the strategy on the training window; the best
parameters are then run, untouched, on the validation window, alongside
buy-and-hold and the random-entry baseline. The validation windows tile the
out-of-sample period, so stitching them gives one honest out-of-sample
record of the whole tune-then-trade process.

Every trial is kept, and each fold's winner gets a deflated Sharpe ratio:
the probability that its training Sharpe beats the best the search would
have found by luck, given how many trials it took.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import optuna
import polars as pl

from backtester.engine import BacktestResult, CostModel, Market, concat_results, trade_log
from backtester.metrics import summary
from backtester.metrics.deflated import deflated_sharpe
from backtester.optimise.baselines import random_entry_baseline
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import SearchSpace, optimise
from backtester.optimise.walkforward import Fold, walk_forward_folds
from backtester.strategies import BuyAndHold


@dataclass
class FoldResult:
    fold: Fold
    train_times: tuple[np.datetime64, np.datetime64]      # first and last bar
    validate_times: tuple[np.datetime64, np.datetime64]
    best_params: dict[str, Any]          # as Optuna sampled them
    params: dict[str, Any]               # the strategy's own description
    trials: int
    pruned: int
    train: dict[str, float]
    validate: dict[str, float]
    buy_hold: dict[str, float]
    random: dict[str, float]
    validate_result: BacktestResult
    buy_hold_result: BacktestResult
    deflation: dict[str, float] = field(default_factory=dict)  # see deflated_sharpe
    trials_table: pl.DataFrame | None = None                    # one row per trial


@dataclass
class WalkForwardResult:
    instrument: str
    timeframe: str
    strategy: str
    space: dict[str, Any]
    costs: CostModel
    train_years: float
    validate_years: float
    gap_bars: int
    anchored: bool
    n_trials: int
    seed: int
    min_trades: int
    random_runs: int
    folds: list[FoldResult] = field(default_factory=list)
    oos: BacktestResult | None = None
    oos_summary: dict[str, float] = field(default_factory=dict)
    buy_hold_oos_summary: dict[str, float] = field(default_factory=dict)

    @property
    def trials_total(self) -> int:
        return sum(f.trials for f in self.folds)

    def trials_frame(self) -> pl.DataFrame:
        """Every trial of every fold."""
        return pl.concat([f.trials_table for f in self.folds if f.trials_table is not None],
                         how="diagonal_relaxed")


def trials_table(study: optuna.Study, fold: int) -> pl.DataFrame:
    """One row per trial: its parameters, training Sharpe (null if pruned) and trades."""
    rows = [{"fold": fold, "trial": t.number,
             "state": "complete" if t.value is not None else "pruned",
             **{k: float(v) for k, v in t.params.items()},
             "sharpe": t.value, "trades": t.user_attrs.get("trades")}
            for t in study.trials]
    return pl.DataFrame(rows, schema_overrides={"sharpe": pl.Float64, "trades": pl.Int64})


def run_fold(market: Market, space: SearchSpace, fold: Fold, costs: CostModel, *,
             n_trials: int, seed: int, min_trades: int, random_runs: int) -> FoldResult:
    """Tune on the fold's training window, then judge the winner, untouched, on
    its validation window against buy-and-hold and random entries."""
    ts = market.timestamps
    (a, b), (v0, v1) = fold.train, fold.validate
    study = optimise(space, market, fold.train, costs, n_trials=n_trials, seed=seed,
                     min_trades=min_trades)
    complete = [t for t in study.trials if t.value is not None]
    if not complete:
        raise RuntimeError(
            f"fold {fold.index}: no trial reached {min_trades} trades on the training "
            f"window; lower min_trades or widen the search space")
    strategy = space.from_params(study.best_params)
    train_r = backtest_window(strategy, market, a, b, costs)
    val_r = backtest_window(strategy, market, v0, v1, costs)
    bh_r = backtest_window(BuyAndHold(), market, v0, v1, costs)
    val_trades = trade_log(val_r)
    return FoldResult(
        fold=fold,
        train_times=(ts[a], ts[b - 1]), validate_times=(ts[v0], ts[v1 - 1]),
        best_params=dict(study.best_params), params=strategy.describe(),
        trials=len(study.trials), pruned=len(study.trials) - len(complete),
        train=summary(train_r), validate=summary(val_r, val_trades),
        buy_hold=summary(bh_r),
        random=random_entry_baseline(market, v0, v1, val_r, costs, runs=random_runs, seed=seed),
        validate_result=val_r, buy_hold_result=bh_r,
        deflation=deflated_sharpe(train_r.net.numpy(), train_r.periods_per_year,
                                  [t.value for t in complete], n_trials=len(study.trials)),
        trials_table=trials_table(study, fold.index),
    )


def walk_forward(market: Market, space: SearchSpace, costs: CostModel | None = None, *,
                 train_years: float = 4.0, validate_years: float = 1.0,
                 gap_bars: int | None = None, anchored: bool = False, n_trials: int = 100,
                 seed: int = 0, min_trades: int = 10, random_runs: int = 100,
                 log=None) -> WalkForwardResult:
    costs = costs or CostModel()
    gap = space.max_lookback() if gap_bars is None else gap_bars
    folds = walk_forward_folds(market.timestamps, train_years, validate_years, gap, anchored)
    wf = WalkForwardResult(market.instrument, market.timeframe, space.name, space.describe(),
                           costs, train_years, validate_years, gap, anchored, n_trials, seed,
                           min_trades, random_runs)
    ts = market.timestamps
    for fold in folds:
        result = run_fold(market, space, fold, costs, n_trials=n_trials, seed=seed + fold.index,
                          min_trades=min_trades, random_runs=random_runs)
        wf.folds.append(result)
        if log:
            (a, b), (v0, v1) = fold.train, fold.validate
            log(f"fold {fold.index}: train {_d(ts[a])}..{_d(ts[b - 1])}, validate "
                f"{_d(ts[v0])}..{_d(ts[v1 - 1])}  {result.params}  "
                f"train Sharpe {result.train['sharpe']:.2f} "
                f"(deflated {result.deflation['deflated_sharpe']:.0%}), "
                f"validate Sharpe {result.validate['sharpe']:.2f}")
    wf.oos = concat_results([f.validate_result for f in wf.folds])
    wf.oos_summary = summary(wf.oos)
    wf.buy_hold_oos_summary = summary(concat_results([f.buy_hold_result for f in wf.folds]))
    return wf


def _d(t: np.datetime64) -> str:
    return str(t.astype("datetime64[D]"))
