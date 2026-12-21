"""Reserve tests for the dashboard, rebuilt from what they logged.

The dashboard never loads reserve bars: every reserve test logs its
bar-by-bar returns and trades, and that is all the Reserve report needs. The
rebuilt summary is checked against the logged metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import polars as pl

from backtester.config import Settings
from backtester.engine import BacktestResult, trade_log
from backtester.metrics import summary
from backtester.metrics.report import METRIC_ROWS
from backtester.reserve import frame_results, list_reserve_tests, when
from backtester.tracking.runs import RunInfo, load_artifact_csv


@dataclass
class ReserveReport:
    run: RunInfo                     # the reserve test's own MLflow run
    attempt: int
    strategy: BacktestResult
    buy_hold: BacktestResult
    summary: dict[str, float]
    buy_hold_summary: dict[str, float]
    train_summary: dict[str, float]
    validate_summary: dict[str, float]  # the walk-forward run's out-of-sample record
    trades: pl.DataFrame
    warnings: list[str] = field(default_factory=list)

    @property
    def walk_forward_run(self) -> str:
        return self.run.params["walk_forward_run"]


def _logged(metrics: dict[str, float], prefix: str) -> dict[str, float]:
    return {k: metrics.get(prefix + k, float("nan")) for k, _, _ in METRIC_ROWS}


def tests_for(settings: Settings, run: RunInfo) -> tuple[list[RunInfo], list[RunInfo]]:
    """(reserve tests of this walk-forward run, of the same strategy, instrument
    and timeframe from any run), oldest first."""
    same = [r for r in reversed(list_reserve_tests(settings))
            if (r.instrument, r.timeframe, r.strategy) ==
            (run.instrument, run.timeframe, run.strategy)]
    return [r for r in same if r.params.get("walk_forward_run") == run.run_id], same


def load_report(run: RunInfo) -> ReserveReport:
    df = load_artifact_csv(run, "reserve_returns.csv")
    if df is None:
        raise ValueError(f"reserve test {run.run_id} has no reserve_returns.csv")
    strat, bh = frame_results(df, float(run.params["periods_per_year"]))
    trades = trade_log(strat)
    s = summary(strat, trades)
    warnings = []
    want = run.metrics.get("reserve_sharpe")
    if want is not None and math.isfinite(s["sharpe"]) and not math.isclose(
            s["sharpe"], want, rel_tol=1e-6, abs_tol=1e-9):
        warnings.append(f"rebuilt reserve Sharpe {s['sharpe']:.4f} differs from the logged "
                        f"{want:.4f}")
    m = run.metrics
    return ReserveReport(run, int(m.get("attempt", 1)), strat, bh, s, summary(bh),
                         _logged(m, "train_"), _logged(m, "validate_"), trades, warnings)


def tests_table(tests: list[RunInfo]) -> pl.DataFrame:
    """One row per reserve test, newest first."""
    rows = [{
        "Tested": when(r), "Instrument": r.instrument, "Timeframe": r.timeframe,
        "Strategy": r.strategy, "Attempt": int(r.metrics.get("attempt", 1)),
        "Validate Sharpe": r.metrics.get("validate_sharpe", float("nan")),
        "Reserve Sharpe": r.metrics.get("reserve_sharpe", float("nan")),
        "Buy-and-hold Sharpe": r.metrics.get("bh_reserve_sharpe", float("nan")),
        "Reserve": f"{r.params.get('reserve_start')} to {r.params.get('reserve_end')}",
        "Parameters": r.params.get("parameters", ""),
        "Commit": r.tags.get("git_commit", "")[:7],
    } for r in tests]
    return pl.DataFrame(rows)
