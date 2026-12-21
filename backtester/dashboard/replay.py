"""Find logged walk-forward runs and replay them for the dashboard.

MLflow holds each run's set-up and per-fold parameters, not trade logs or
indicator values. Backtests take milliseconds and are deterministic, so the
dashboard rebuilds everything by re-running each fold with its logged
parameters on the same bars. The replay is checked against the logged
validation Sharpe; if the bars or the code have changed since the run, the
replay says so rather than showing different numbers silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import mlflow
import polars as pl

from backtester.config import Settings
from backtester.data import load_bars
from backtester.engine import BacktestResult, CostModel, Market, concat_results, trade_log
from backtester.metrics import summary
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import EMACrossoverSpace, SearchSpace, space_from_logged
from backtester.optimise.walkforward import Fold, walk_forward_folds
from backtester.strategies import BuyAndHold, EMACrossover, IndicatorLine, Strategy
from backtester.tracking.mlflow_log import git_state
from backtester.tracking.runs import (  # noqa: F401  (re-exported for the pages)
    RunInfo,
    costs_from_logged,
    list_runs,
    load_artifact_csv,
    logged_bool,
    logged_opt,
)


@dataclass
class ReplayedFold:
    fold: Fold
    strategy: Strategy
    params: dict[str, Any]           # the strategy's own description
    search_params: dict[str, float]  # the values Optuna chose (empty for old runs)
    train: BacktestResult
    validate: BacktestResult
    buy_hold: BacktestResult
    train_summary: dict[str, float]
    validate_summary: dict[str, float]
    buy_hold_summary: dict[str, float]
    train_trades: pl.DataFrame
    validate_trades: pl.DataFrame
    logged: dict[str, float]         # the fold's logged metrics (incl. random baseline)


@dataclass
class Replay:
    run: RunInfo
    bars: pl.DataFrame               # the run's bars, with mid prices
    market: Market
    costs: CostModel
    folds: list[ReplayedFold]
    oos: BacktestResult
    buy_hold_oos: BacktestResult
    oos_summary: dict[str, float]
    buy_hold_oos_summary: dict[str, float]
    space: SearchSpace | None = None
    trials: pl.DataFrame | None = None  # every Optuna trial, if the run logged them
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _day(t) -> str:
    return str(t.astype("datetime64[D]"))


def indicator_lines(strategy: Strategy, market: Market, start: int,
                    end: int) -> dict[str, IndicatorLine]:
    """The strategy's indicators for bars [start, end), warmed up on earlier bars
    exactly as the backtest does."""
    lo = max(0, start - strategy.warmup())
    lines = strategy.indicators(market.window(lo, end))
    return {k: IndicatorLine(v.values[start - lo:], v.group, v.panel, v.dash)
            for k, v in lines.items()}


def replay_run(run: RunInfo, settings: Settings) -> Replay:
    p = run.params
    bars = load_bars(run.instrument, run.timeframe, logged_opt(p.get("bars_start")),
                     logged_opt(p.get("bars_end")), settings=settings)
    market = Market.from_bars(bars)
    costs = costs_from_logged(p)
    space = space_from_logged(run.strategy, p)
    folds = walk_forward_folds(market.timestamps, float(p["train_years"]),
                               float(p["validate_years"]), int(p["gap_bars"]),
                               logged_bool(p["anchored"]))

    children = mlflow.MlflowClient(tracking_uri=run.tracking_uri).search_runs(
        [run.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{run.run_id}'",
        max_results=1000)
    by_fold = {int(c.data.params["fold"]): c.data for c in children}

    warnings: list[str] = []
    notes: list[str] = []
    if len(by_fold) != len(folds):
        warnings.append(f"the run logged {len(by_fold)} folds but the bars now give "
                        f"{len(folds)}: the data has changed since the run")
    ts = market.timestamps
    out: list[ReplayedFold] = []
    rounded = False
    for fold in folds:
        child = by_fold.get(fold.index)
        if child is None:
            continue
        cp = child.params
        opt = {k[len("opt_"):]: float(v) for k, v in cp.items() if k.startswith("opt_")}
        if opt:
            strategy = space.from_params(opt)
        elif isinstance(space, EMACrossoverSpace):  # logged before exact parameters were kept
            rounded = True
            strategy = EMACrossover(float(cp["fast_period"]), float(cp["slow_period"]),
                                    bias_corrected=space.bias_corrected,
                                    long_only=space.long_only)
        else:
            raise ValueError(f"fold {fold.index} of run {run.run_id} has no parameters")
        (a, b), (v0, v1) = fold.train, fold.validate
        if cp.get("validate_start") != _day(ts[v0]):
            warnings.append(f"fold {fold.index}: validation now starts {_day(ts[v0])}, "
                            f"the run logged {cp.get('validate_start')}")
        train = backtest_window(strategy, market, a, b, costs)
        val = backtest_window(strategy, market, v0, v1, costs)
        bh = backtest_window(BuyAndHold(), market, v0, v1, costs)
        val_trades = trade_log(val)
        rf = ReplayedFold(
            fold=fold, strategy=strategy, params=strategy.describe(), search_params=opt,
            train=train,
            validate=val, buy_hold=bh, train_summary=summary(train),
            validate_summary=summary(val, val_trades), buy_hold_summary=summary(bh),
            train_trades=trade_log(train), validate_trades=val_trades,
            logged=dict(child.metrics))
        got, want = rf.validate_summary["sharpe"], child.metrics.get("val_sharpe")
        if want is not None and math.isfinite(got) and not math.isclose(
                got, want, rel_tol=1e-6, abs_tol=1e-9):
            why = ("this run predates exact-parameter logging, so its periods were rounded"
                   if rounded else "the bars or the code have changed since the run")
            warnings.append(f"fold {fold.index}: replayed validation Sharpe {got:.4f} differs "
                            f"from the logged {want:.4f} ({why})")
        out.append(rf)

    if not out:
        raise ValueError("no folds could be replayed")
    commit = run.tags.get("git_commit")
    head = git_state()["git_commit"]
    if commit and commit != head:
        notes.append(f"logged at commit {commit[:7]}; the code is now at {head[:7]}")
    oos = concat_results([f.validate for f in out])
    bh_oos = concat_results([f.buy_hold for f in out])
    return Replay(run=run, bars=bars, market=market, costs=costs, folds=out, oos=oos,
                  buy_hold_oos=bh_oos, oos_summary=summary(oos),
                  buy_hold_oos_summary=summary(bh_oos), space=space,
                  trials=load_artifact_csv(run, "trials.csv"), warnings=warnings, notes=notes)
