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
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import mlflow
import polars as pl
import torch

from backtester.config import Settings
from backtester.data import load_bars
from backtester.engine import BacktestResult, CostModel, Market, concat_results, trade_log
from backtester.indicators import bias_corrected_ema, ema
from backtester.metrics import summary
from backtester.optimise.evaluate import backtest_window
from backtester.optimise.search import EMACrossoverSpace
from backtester.optimise.walkforward import Fold, walk_forward_folds
from backtester.strategies import BuyAndHold, EMACrossover, Strategy
from backtester.tracking.mlflow_log import git_state, tracking_dir, tracking_uri


@dataclass(frozen=True)
class RunInfo:
    run_id: str
    experiment_id: str
    start_time: int                  # ms since the epoch
    params: dict[str, str]
    metrics: dict[str, float]
    tags: dict[str, str]
    tracking_uri: str                # the store the run was found in

    @property
    def instrument(self) -> str:
        return self.params["instrument"]

    @property
    def timeframe(self) -> str:
        return self.params["timeframe"]

    @property
    def strategy(self) -> str:
        return self.params["strategy"]

    @property
    def label(self) -> str:
        when = datetime.fromtimestamp(self.start_time / 1000, UTC).strftime("%Y-%m-%d %H:%M")
        sr = self.metrics.get("oos_sharpe", float("nan"))
        return (f"{when} · {self.instrument} {self.timeframe} {self.strategy} · "
                f"{int(self.metrics.get('n_folds', 0))} folds · OOS Sharpe {sr:.2f}")


@dataclass
class ReplayedFold:
    fold: Fold
    strategy: Strategy
    params: dict[str, Any]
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
    space: EMACrossoverSpace | None = None
    trials: pl.DataFrame | None = None  # every Optuna trial, if the run logged them
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _client(settings: Settings) -> mlflow.MlflowClient:
    return mlflow.MlflowClient(tracking_uri=tracking_uri(settings))


def list_runs(settings: Settings, experiment: str = "walk_forward") -> list[RunInfo]:
    """Walk-forward (parent) runs, newest first. Empty if nothing is logged yet."""
    if not (tracking_dir(settings) / "mlflow.db").exists():
        return []  # don't create an empty tracking store just by looking
    client = _client(settings)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return []
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"],
                              max_results=1000)
    return [
        RunInfo(r.info.run_id, r.info.experiment_id, r.info.start_time, dict(r.data.params),
                dict(r.data.metrics), dict(r.data.tags), tracking_uri(settings))
        for r in runs if "mlflow.parentRunId" not in r.data.tags
    ]


def load_artifact_csv(run: RunInfo, name: str) -> pl.DataFrame | None:
    """A CSV artifact of ``run``, or None if it wasn't logged."""
    client = mlflow.MlflowClient(tracking_uri=run.tracking_uri)
    if name not in {a.path for a in client.list_artifacts(run.run_id)}:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        return pl.read_csv(client.download_artifacts(run.run_id, name, tmp))


def _bool(v: str) -> bool:
    return v == "True"


def _opt(v: str | None) -> str | None:
    return None if v in (None, "", "none") else v


def _day(t) -> str:
    return str(t.astype("datetime64[D]"))


def ema_lines(strategy: EMACrossover, market: Market, start: int,
              end: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The fast and slow EMAs for bars [start, end), warmed up on earlier bars
    exactly as the backtest does."""
    lo = max(0, start - strategy.warmup())
    close = market.window(lo, end).close
    avg = bias_corrected_ema if strategy.bias_corrected else ema
    with torch.no_grad():
        fast = avg(close, strategy.fast_alpha.to(close.dtype))
        slow = avg(close, strategy.slow_alpha.to(close.dtype))
    return fast[start - lo:], slow[start - lo:]


def replay_run(run: RunInfo, settings: Settings) -> Replay:
    p = run.params
    if run.strategy != "ema_crossover":
        raise ValueError(f"don't know how to replay strategy {run.strategy!r}")
    bars = load_bars(run.instrument, run.timeframe, _opt(p.get("bars_start")),
                     _opt(p.get("bars_end")), settings=settings)
    market = Market.from_bars(bars)
    costs = CostModel(float(p["commission_bps"]), float(p["slippage_bps"]),
                      float(p["swap_long_annual"]), float(p["swap_short_annual"]),
                      _bool(p["use_spread"]))
    space = EMACrossoverSpace(float(p["space_slow_min"]), float(p["space_slow_max"]),
                              float(p["space_fast_ratio_min"]), float(p["space_fast_ratio_max"]),
                              bias_corrected=_bool(p["space_bias_corrected"]),
                              long_only=_bool(p["space_long_only"]))
    folds = walk_forward_folds(market.timestamps, float(p["train_years"]),
                               float(p["validate_years"]), int(p["gap_bars"]),
                               _bool(p["anchored"]))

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
        if "opt_slow_period" in cp:
            strategy = space.from_params({"slow_period": float(cp["opt_slow_period"]),
                                          "fast_ratio": float(cp["opt_fast_ratio"])})
        else:  # runs logged before exact parameters were recorded
            rounded = True
            strategy = EMACrossover(float(cp["fast_period"]), float(cp["slow_period"]),
                                    bias_corrected=space.bias_corrected,
                                    long_only=space.long_only)
        (a, b), (v0, v1) = fold.train, fold.validate
        if cp.get("validate_start") != _day(ts[v0]):
            warnings.append(f"fold {fold.index}: validation now starts {_day(ts[v0])}, "
                            f"the run logged {cp.get('validate_start')}")
        train = backtest_window(strategy, market, a, b, costs)
        val = backtest_window(strategy, market, v0, v1, costs)
        bh = backtest_window(BuyAndHold(), market, v0, v1, costs)
        val_trades = trade_log(val)
        rf = ReplayedFold(
            fold=fold, strategy=strategy, params=strategy.describe(), train=train,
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
