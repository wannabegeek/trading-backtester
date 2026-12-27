"""Command line: do monthly carry and momentum rankings make money after costs?

    python -m backtester.data.macro               # download the data first
    python -m backtester.ranking_study            # judge and log to MLflow
    python -m backtester.ranking_study --no-track

Three fixed rules on eight currencies, nothing tuned, each judged against a
pass mark set before any result was seen. There are deliberately no options
for lookback, currencies, dates or costs. Design:
docs/superpowers/specs/2026-12-27-currency-ranking-design.md
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import polars as pl

from backtester.config import Settings, load_settings
from backtester.data.loader import load_bars
from backtester.data.macro import CURRENCIES, FRED, load_macro
from backtester.metrics.deflated import expected_max_sharpe, probabilistic_sharpe, return_moments
from backtester.metrics.report import max_drawdown, sharpe_ratio
from backtester.ranking import (
    BROKER_CUT,
    LOOKBACK,
    RULES,
    SLIPPAGE_BPS,
    SLOTS,
    MonthlyRun,
    run_rule,
    spreads_by_year,
)
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)

EXPERIMENT = "ranking_study"
PER_YEAR = 12

# The pass mark. Frozen: see the design.
LINES = ("sharpe", "deflated", "halves", "since_2011", "drop_one")
MIN_SHARPE = 0.5
MIN_DEFLATED = 0.95
NEW_DATA = np.datetime64("2011-01")  # both papers' data ends by January 2010
CRISIS = (np.datetime64("2008-08"), np.datetime64("2009-01"))


@dataclass
class Verdict:
    rule: str
    sharpe: float              # after all costs
    gross_sharpe: float        # spot and interest, before all costs
    deflated: float
    lines: dict[str, bool]
    without: dict[str, float]  # currency removed -> net % a year

    @property
    def passed(self) -> bool:
        return all(self.lines.values())


def _pct_yr(x: np.ndarray) -> float:
    return float(x.sum()) / (x.size / PER_YEAR) * 100


def judge(rule: str, values: pl.DataFrame, rates: pl.DataFrame,
          spreads: dict[str, dict[int, float]]) -> Verdict:
    run = run_rule(rule, values, rates, spreads)
    net = run.net
    sharpe = sharpe_ratio(net, PER_YEAR)
    luck = expected_max_sharpe(len(RULES), PER_YEAR / net.size) / math.sqrt(PER_YEAR)
    m = return_moments(net)
    deflated = probabilistic_sharpe(m["sharpe"], luck, m["n"], m["skew"], m["kurtosis"])
    without = {c: _pct_yr(run_rule(rule, values, rates, spreads, exclude=c).net)
               for c in CURRENCIES}
    half = net.size // 2
    lines = {
        "sharpe": sharpe >= MIN_SHARPE,
        "deflated": deflated >= MIN_DEFLATED,
        "halves": bool(net[:half].sum() > 0 and net[half:].sum() > 0),
        "since_2011": bool(net[run.months >= NEW_DATA].sum() > 0),
        "drop_one": all(x > 0 for x in without.values()),
    }
    return Verdict(rule, sharpe, sharpe_ratio(run.spot + run.interest, PER_YEAR), deflated,
                   lines, without)


def details(run: MonthlyRun) -> dict[str, float]:
    """Information only: none of this can change a verdict."""
    crisis = run.net[(run.months >= CRISIS[0]) & (run.months <= CRISIS[1])]
    before_cut, cut = run.net.sum() + run.cut.sum(), run.cut.sum()
    return {
        "net_pct_yr": _pct_yr(run.net), "spot_pct_yr": _pct_yr(run.spot),
        "interest_pct_yr": _pct_yr(run.interest), "cut_pct_yr": _pct_yr(run.cut),
        "trading_pct_yr": _pct_yr(run.trading),
        "worst_fall_pct": -max_drawdown(np.cumprod(1 + run.net)) * 100,
        "crisis_2008_pct": (float(np.prod(1 + crisis)) - 1) * 100,
        "break_even_cut_pct": float(before_cut / cut) * BROKER_CUT * 100 if cut else math.nan,
    }


def verdict_table(verdicts: list[Verdict]) -> pl.DataFrame:
    return pl.DataFrame([{
        "rule": v.rule, "net_sharpe": v.sharpe, "gross_sharpe": v.gross_sharpe,
        "deflated_score": v.deflated,
        **{k: "pass" if v.lines[k] else "FAIL" for k in LINES},
        "verdict": "PASS" if v.passed else "FAIL",
    } for v in verdicts])


def log_study(verdict: Verdict, run: MonthlyRun, settings: Settings) -> str:
    """Log one rule to the study's own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    created = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                                run_name=verdict.rule, tags=git_state())
    run_id, now = created.info.run_id, int(time.time() * 1000)
    client.log_batch(run_id, params=_params({
        "rule": verdict.rule, "currencies": ",".join(CURRENCIES), "slots": SLOTS,
        "lookback_months": LOOKBACK, "slippage_bps": SLIPPAGE_BPS, "broker_cut": BROKER_CUT,
        "start": run.months[0], "end": run.months[-1], "passed": verdict.passed,
        **{f"line_{k}": v for k, v in verdict.lines.items()},
    }), metrics=_metrics("", {
        "sharpe": verdict.sharpe, "gross_sharpe": verdict.gross_sharpe,
        "deflated": verdict.deflated, **details(run),
        **{f"without_{c}_pct_yr": x for c, x in verdict.without.items()},
    }, now))
    table = pl.DataFrame({
        "month": [str(m) for m in run.months], "net": run.net, "spot": run.spot,
        "interest": run.interest, "cut": run.cut, "trading": run.trading,
        **{f"weight_{c}": run.weights[:, i] for i, c in enumerate(CURRENCIES)}})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "monthly_returns.csv"
        table.write_csv(path)
        client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()

    values, rates = load_macro(settings)
    pairs = {c: f"{c}USD" if usd_per_unit else f"USD{c}"
             for c, (_, usd_per_unit) in FRED.items()}
    spreads = spreads_by_year({c: load_bars(pair, "1h", settings=settings)
                               for c, pair in pairs.items()})
    runs = {rule: run_rule(rule, values, rates, spreads) for rule in RULES}
    verdicts = [judge(rule, values, rates, spreads) for rule in RULES]

    first = runs[RULES[0]].months
    print(f"{first[0]} to {first[-1]}, {first.size} months")
    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, float_precision=2,
                   tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
        print(verdict_table(verdicts))
        print("\nDetails (information only)")
        print(pl.DataFrame([{"rule": k, **details(r)} for k, r in runs.items()]))
        print("\nNet % a year with one currency removed")
        print(pl.DataFrame([{"rule": v.rule, **v.without} for v in verdicts]))
    if not args.no_track:
        for v in verdicts:
            print(f"logged {v.rule}: {log_study(v, runs[v.rule], settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
