"""Command line: the one-off test of a strategy on the locked reserve.

    python -m backtester.reserve --list
    python -m backtester.reserve <run id>              # shows the plan; touches nothing
    python -m backtester.reserve <run id> --confirm    # runs the test, once
    python -m backtester.reserve <run id> --confirm --again "why a second look is fair"

A reserve test repeats a logged walk-forward run's procedure one last time:
Optuna re-tunes the strategy on the training window just before the reserve
cutoff (same length, gap, trial count and costs as the run's folds), and the
winner trades every reserve bar, untouched, against buy-and-hold and random
entries. It is logged to MLflow (experiment ``reserve``) with its returns and
trades, so the dashboard can show it without loading the reserve again.

Each strategy is meant to see the reserve once per instrument and timeframe.
A second test of the same combination is refused unless ``--again`` gives a
reason; it is then numbered, and the dashboard shows every attempt. Every
load of reserve bars is also written to the holdout access log.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow.entities import Metric

from backtester.config import Settings, load_settings
from backtester.data import load_bars
from backtester.engine import BacktestResult, Market, trade_log
from backtester.optimise.runner import FoldResult, run_fold
from backtester.optimise.search import space_from_logged
from backtester.optimise.walkforward import Fold, reserve_fold
from backtester.run import format_table
from backtester.strategies.base import summarise
from backtester.tracking.mlflow_log import (
    _deflation,
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)
from backtester.tracking.runs import (
    RunInfo,
    costs_from_logged,
    find_run,
    logged_bool,
    logged_opt,
    search_from_logged,
)

EXPERIMENT = "reserve"
MIN_RESERVE_BARS = 20


class ReserveAlreadyTested(PermissionError):
    """Raised when the combination has seen the reserve and no reason was given."""


def _day(t) -> str:
    return str(np.datetime64(t, "D"))


def _cutoff(settings: Settings) -> np.datetime64:
    return np.datetime64(settings.holdout.cutoff.astimezone(UTC).replace(tzinfo=None), "us")


def previous_tests(settings: Settings, instrument: str, timeframe: str,
                   strategy: str) -> list[RunInfo]:
    """Reserve tests already run for this combination, oldest first."""
    return [r for r in reversed(list_reserve_tests(settings))
            if (r.instrument, r.timeframe, r.strategy) == (instrument, timeframe, strategy)]


def list_reserve_tests(settings: Settings) -> list[RunInfo]:
    """Every reserve test, newest first."""
    from backtester.tracking.runs import list_runs
    return list_runs(settings, experiment=EXPERIMENT)


@dataclass
class ReservePlan:
    run: RunInfo
    fold: Fold
    train_dates: tuple[str, str]
    reserve_start: str
    previous: list[RunInfo] = field(default_factory=list)

    @property
    def attempt(self) -> int:
        return len(self.previous) + 1


def _bars(run: RunInfo, settings: Settings, *, reason: str | None = None) -> pl.DataFrame:
    """The run's bars; through to the latest stored bar only with a reason (which
    loads, and logs access to, the reserve)."""
    start = logged_opt(run.params.get("bars_start"))
    if reason is None:
        return load_bars(run.instrument, run.timeframe, start, settings=settings)
    return load_bars(run.instrument, run.timeframe, start, holdout=True, reason=reason,
                     settings=settings)


def _fold(run: RunInfo, timestamps: np.ndarray, settings: Settings) -> Fold:
    p = run.params
    return reserve_fold(timestamps, _cutoff(settings), float(p["train_years"]),
                        int(p["gap_bars"]), logged_bool(p["anchored"]),
                        index=int(run.metrics.get("n_folds", 0)))


def plan(run: RunInfo, settings: Settings) -> ReservePlan:
    """What a reserve test of ``run`` would do. Reads only bars before the cutoff."""
    bars = _bars(run, settings)
    market = Market.from_bars(bars)
    fold = _fold(run, market.timestamps, settings)
    (a, b), _ = fold.train, fold.validate
    t = market.timestamps
    return ReservePlan(run, fold, (_day(t[a]), _day(t[b - 1])), _day(_cutoff(settings)),
                       previous_tests(settings, run.instrument, run.timeframe, run.strategy))


@dataclass
class ReserveTest:
    run: RunInfo                     # the walk-forward run being tested
    result: FoldResult               # its "validate" window is the reserve
    attempt: int
    reason: str | None               # why a repeat was allowed (attempt > 1)
    tested_at: str


def run_reserve_test(run: RunInfo, settings: Settings, *, again: str | None = None,
                     log=None) -> ReserveTest:
    """Re-tune on the window before the cutoff, then trade the whole reserve."""
    previous = previous_tests(settings, run.instrument, run.timeframe, run.strategy)
    if previous and not (again and again.strip()):
        first = previous[0]
        raise ReserveAlreadyTested(
            f"{run.strategy} on {run.instrument} {run.timeframe} has already been tested on "
            f"the reserve ({len(previous)} time(s); first on {when(first)}, Sharpe "
            f"{first.metrics.get('reserve_sharpe', float('nan')):.2f}). Pass --again with a "
            f"reason to test it again; the attempt is numbered and shown on the dashboard.")
    attempt = len(previous) + 1
    p = run.params
    reason = (f"reserve test {attempt} of walk-forward run {run.run_id}: {run.strategy} "
              f"{run.instrument} {run.timeframe}" + (f"; again because: {again.strip()}"
                                                     if attempt > 1 else ""))
    market = Market.from_bars(_bars(run, settings, reason=reason))
    fold = _fold(run, market.timestamps, settings)
    r0, r1 = fold.validate
    if r1 - r0 < MIN_RESERVE_BARS:
        raise ValueError(f"only {r1 - r0} reserve bars are stored; fetch more data first")
    space = space_from_logged(run.strategy, p)
    result = run_fold(market, space, fold, costs_from_logged(p),
                      settings=search_from_logged(p),
                      seed=int(p["seed"]) + fold.index, min_trades=int(p["min_trades"]),
                      random_runs=int(p["random_runs"]))
    if log:
        log(f"trained {_day(result.train_times[0])}..{_day(result.train_times[1])}, "
            f"reserve {_day(result.validate_times[0])}..{_day(result.validate_times[1])}: "
            f"{summarise(result.params)}")
    return ReserveTest(run, result, attempt, again.strip() if attempt > 1 and again else None,
                       datetime.now(UTC).isoformat(timespec="seconds"))


def when(r: RunInfo) -> str:
    return datetime.fromtimestamp(r.start_time / 1000, UTC).strftime("%Y-%m-%d %H:%M UTC")


# ---- logging ----------------------------------------------------------------------

RESULT_COLUMNS = ("position", "gross", "trading_cost", "financing", "net", "entry_price")
EXIT_COLUMN = "exit_price"  # added later: older logged runs lack it


def result_frame(strategy: BacktestResult, buy_hold: BacktestResult) -> pl.DataFrame:
    """Both backtests bar by bar, enough to rebuild them (see ``frame_results``)."""
    cols: dict[str, object] = {"entry_time": strategy.entry_times}
    for prefix, r in (("", strategy.detach()), ("bh_", buy_hold.detach())):
        for c, v in zip(RESULT_COLUMNS, (r.positions, r.gross, r.trading_cost, r.financing,
                                         r.net, r.entry_prices), strict=True):
            cols[prefix + c] = v.numpy()
        if r.exit_prices is not None:
            cols[prefix + EXIT_COLUMN] = r.exit_prices.numpy()
    return pl.DataFrame(cols)


def frame_results(df: pl.DataFrame, periods_per_year: float) -> tuple[BacktestResult,
                                                                      BacktestResult]:
    import torch
    col = df["entry_time"]
    if col.dtype == pl.String:
        col = col.str.to_datetime(time_unit="us")
    times = col.cast(pl.Datetime("us")).to_numpy()
    out = []
    for prefix in ("", "bh_"):
        t = [torch.tensor(df[prefix + c].to_numpy(), dtype=torch.float64)
             for c in RESULT_COLUMNS]
        exit_prices = (torch.tensor(df[prefix + EXIT_COLUMN].to_numpy(), dtype=torch.float64)
                       if prefix + EXIT_COLUMN in df.columns else None)
        out.append(BacktestResult(t[0], t[1], t[2], t[3], t[4], times, t[5], periods_per_year,
                                  exit_prices))
    return out[0], out[1]


def log_reserve_test(test: ReserveTest, settings: Settings) -> str:
    """Log ``test`` to the ``reserve`` experiment and return its run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    exp_id = _experiment_id(client, EXPERIMENT, settings)
    f, run = test.result, test.run
    now = int(time.time() * 1000)
    keep = ("instrument", "timeframe", "strategy", "commission_bps", "slippage_bps",
            "swap_long_annual", "swap_short_annual", "use_spread", "train_years", "gap_bars",
            "anchored", "n_trials", "seed", "min_trades", "random_runs", "bars_start",
            "method", "restarts", "steps", "lr")
    params = {k: run.params[k] for k in keep if k in run.params}
    params.update({k: v for k, v in run.params.items() if k.startswith("space_")})
    params.update({
        "walk_forward_run": run.run_id, "attempt": test.attempt,
        "again_reason": test.reason or "none", "tested_at": test.tested_at,
        "train_start": _day(f.train_times[0]), "train_end": _day(f.train_times[1]),
        "reserve_start": _day(f.validate_times[0]), "reserve_end": _day(f.validate_times[1]),
        "cutoff": settings.holdout.cutoff.isoformat(), "trials": f.trials, "pruned": f.pruned,
        "periods_per_year": repr(float(f.validate_result.periods_per_year)),
        "parameters": summarise(f.params),
        **{f"opt_{k}": repr(float(v)) for k, v in f.best_params.items()},
    })
    validated = {k[len("oos_"):]: v for k, v in run.metrics.items() if k.startswith("oos_")}
    rr = client.create_run(
        exp_id, run_name=f"reserve {test.attempt}: {run.instrument} {run.timeframe} "
                         f"{run.strategy}",
        tags={"strategy": run.strategy, "attempt": str(test.attempt), **git_state()})
    rid = rr.info.run_id
    client.log_batch(rid, params=[*_params(params)], metrics=[
        Metric("attempt", test.attempt, now, 0),
        *_metrics("train_", f.train, now), *_metrics("reserve_", f.validate, now),
        *_metrics("bh_reserve_", f.buy_hold, now), *_metrics("", f.random, now),
        *_metrics("", _deflation(f), now), *_metrics("validate_", validated, now),
    ])
    with tempfile.TemporaryDirectory() as tmp:
        files = {"reserve_returns.csv": result_frame(f.validate_result, f.buy_hold_result),
                 "trades.csv": trade_log(f.validate_result)}
        if f.trials_table is not None:
            files["trials.csv"] = f.trials_table
        for name, df in files.items():
            path = Path(tmp) / name
            df.write_csv(path)
            client.log_artifact(rid, str(path))
    client.set_terminated(rid)
    return rid


# ---- command line --------------------------------------------------------------

def _list(settings: Settings) -> int:
    tests = list_reserve_tests(settings)
    if not tests:
        print("No reserve tests yet.")
        return 0
    print(f"{'tested':<20}  {'test':<36}  {'#':>2}  {'validate SR':>11}  {'reserve SR':>10}  "
          f"{'B&H SR':>7}  parameters")
    for r in tests:
        m = r.metrics
        sr = {k: m.get(k, float("nan"))
              for k in ("validate_sharpe", "reserve_sharpe", "bh_reserve_sharpe")}
        print(f"{when(r):<20}  {r.instrument + ' ' + r.timeframe + ' ' + r.strategy:<36}  "
              f"{int(m.get('attempt', 1)):>2}  {sr['validate_sharpe']:>11.2f}  "
              f"{sr['reserve_sharpe']:>10.2f}  {sr['bh_reserve_sharpe']:>7.2f}  "
              f"{r.params.get('parameters', '')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_id", nargs="?", help="walk-forward run id (or a unique prefix)")
    p.add_argument("--list", action="store_true", help="list the reserve tests run so far")
    p.add_argument("--confirm", action="store_true",
                   help="run the test (without it, only the plan is shown)")
    p.add_argument("--again", metavar="REASON",
                   help="allow a repeat test of the same strategy, instrument and timeframe")
    args = p.parse_args(argv)
    settings = load_settings()
    if args.list:
        return _list(settings)
    if not args.run_id:
        p.error("give a walk-forward run id, or --list")
    try:
        run = find_run(settings, args.run_id)
        pl_ = plan(run, settings)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    vsr = run.metrics.get("oos_sharpe", float("nan"))
    print(f"Reserve test {pl_.attempt} of {run.strategy} on {run.instrument} {run.timeframe} "
          f"(walk-forward run {run.run_id[:8]}, validation Sharpe {vsr:.2f})")
    print(f"  re-tune on {pl_.train_dates[0]}..{pl_.train_dates[1]} "
          f"({run.method}, {run.params['n_trials']} trials, gap {run.params['gap_bars']} bars)")
    print(f"  then trade every bar from {pl_.reserve_start} to the latest stored bar")
    for prev in pl_.previous:
        print(f"  already tested on {when(prev)}: reserve Sharpe "
              f"{prev.metrics.get('reserve_sharpe', float('nan')):.2f}")
    if not args.confirm:
        print("\nNothing has been run. The reserve is meant to be used once per strategy, "
              "instrument and timeframe;\nadd --confirm to run the test.")
        return 0

    try:
        test = run_reserve_test(run, settings, again=args.again, log=print)
    except ReserveAlreadyTested as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    f = test.result
    print("\nReserve (untouched by any tuning):\n")
    print(format_table({"Strategy": f.validate, "Buy and hold": f.buy_hold}))
    rnd = f.random.get("strategy_percentile", float("nan"))
    if math.isfinite(rnd):
        print(f"\nBeat {rnd:.0%} of {run.params['random_runs']} random-entry runs.")
    rid = log_reserve_test(test, settings)
    print(f"\nLogged to MLflow run {rid} (experiment '{EXPERIMENT}').")
    return 0


if __name__ == "__main__":
    sys.exit(main())
