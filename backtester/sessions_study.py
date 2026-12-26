"""Command line: do the published time-of-day rules make money after costs?

    python -m backtester.sessions_study              # judge and log to MLflow
    python -m backtester.sessions_study --no-track   # judge only

Three fixed rules, nothing tuned, each judged on the equal-weight pool of its
pairs against a pass mark set before any result was seen. There are
deliberately no options for hours, pairs, dates or costs. Design:
docs/superpowers/specs/2026-12-26-time-of-day-design.md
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
from backtester.engine import BacktestResult, CostModel, Market, run_backtest, trade_log
from backtester.metrics.deflated import expected_max_sharpe, probabilistic_sharpe, return_moments
from backtester.metrics.report import sharpe_ratio
from backtester.strategies.sessions import HOUR, NY, PAIRS, RULES, Sessions, local_times
from backtester.tracking.mlflow_log import (
    _experiment_id,
    _metrics,
    _params,
    git_state,
    tracking_dir,
    tracking_uri,
)

EXPERIMENT = "sessions_study"
COSTS = CostModel()

# The pass mark. Frozen: see the design.
LINES = ("sharpe", "deflated", "pairs", "halves", "since_2020", "shifts")
MIN_SHARPE = 0.5
MIN_DEFLATED = 0.95
MIN_PAIRS = 4
MIN_SHIFTS = 18
NEW_DATA = np.datetime64("2020-01-01", "us")  # the fixes paper's data ends in 2019
VOLUME_DAYS = 20

YEAR = np.timedelta64(round(365.25 * 86400), "s")


@dataclass
class PairRun:
    instrument: str
    result: BacktestResult
    carried_gap: int       # held bars whose fill interval is longer than an hour
    carried_rollover: int  # held bars whose fill interval contains 17:00 New York


@dataclass
class Verdict:
    rule: str
    sharpe: float        # pooled, after costs
    gross_sharpe: float  # pooled, before costs
    deflated: float
    lines: dict[str, bool | None]  # None: not applicable, or not run
    shifts_beaten: int | None

    @property
    def passed(self) -> bool:
        return self.lines["shifts"] is True and False not in self.lines.values()


def _carried(market: Market, result: BacktestResult) -> tuple[int, int]:
    held = result.positions.numpy() != 0
    start, end = market.timestamps[1:-1], market.timestamps[2:]

    def session(t: np.ndarray) -> np.ndarray:  # the trading day, which starts at 17:00
        wall = local_times(t, NY).dt.replace_time_zone(None).to_numpy()
        return (wall + 7 * HOUR).astype("datetime64[D]")

    crosses = session(start) != session(end - np.timedelta64(1, "us"))
    return int((held & (end - start > HOUR)).sum()), int((held & crosses).sum())


def run_rule(rule: str, markets: dict[str, Market], shift: int = 0) -> list[PairRun]:
    missing = [p for p in RULES[rule] if p not in markets]
    if missing:
        raise ValueError(f"{rule} needs bars for {', '.join(missing)}")
    runs = []
    for pair in RULES[rule]:
        m = markets[pair]
        r = run_backtest(m, Sessions(rule, pair, shift).positions(m), COSTS)
        runs.append(PairRun(pair, r, *_carried(m, r)))
    return runs


def pool(runs: list[PairRun]) -> pl.DataFrame:
    """Equal-weight mean returns per bar. A pair without a bar earns zero there."""
    frames = [pl.DataFrame({"entry_time": r.result.entry_times, "gross": r.result.gross.numpy(),
                            "net": r.result.net.numpy()}) for r in runs]
    return (pl.concat(frames).group_by("entry_time")
            .agg(pl.col("gross", "net").sum() / len(runs)).sort("entry_time"))


def _span(times: np.ndarray) -> tuple[float, float]:
    """Years covered, and bars per year."""
    years = float((times[-1] - times[0]) / YEAR)
    return years, (times.size - 1) / years


def judge(rule: str, markets: dict[str, Market]) -> Verdict:
    runs = run_rule(rule, markets)
    pooled = pool(runs)
    t, net, gross = (pooled[c].to_numpy() for c in ("entry_time", "net", "gross"))
    years, ppy = _span(t)
    sharpe, gross_sharpe = sharpe_ratio(net, ppy), sharpe_ratio(gross, ppy)

    luck = expected_max_sharpe(len(RULES), 1 / years) / math.sqrt(ppy)
    m = return_moments(net)
    deflated = probabilistic_sharpe(m["sharpe"], luck, m["n"], m["skew"], m["kurtosis"])

    early = t < t[0] + (t[-1] - t[0]) / 2
    lines: dict[str, bool | None] = {
        "sharpe": sharpe >= MIN_SHARPE,
        "deflated": deflated >= MIN_DEFLATED,
        "pairs": sum(float(r.result.net.sum()) > 0 for r in runs) >= MIN_PAIRS,
        "halves": bool(net[early].sum() > 0 and net[~early].sum() > 0),
        "since_2020": None if rule == "home_hours" else bool(net[t >= NEW_DATA].sum() > 0),
        "shifts": None,
    }
    beaten = None
    if False not in lines.values():  # a failed rule must not reveal returns at other hours
        others = [pool(run_rule(rule, markets, k)) for k in range(1, 24)]
        beaten = sum(gross_sharpe > sharpe_ratio(o["gross"].to_numpy(),
                                                 _span(o["entry_time"].to_numpy())[1])
                     for o in others)
        lines["shifts"] = beaten >= MIN_SHIFTS
    return Verdict(rule, sharpe, gross_sharpe, deflated, lines, beaten)


def relative_volume(bars: pl.DataFrame) -> pl.DataFrame:
    """Volume over the mean of the previous 20 bars at the same New York hour."""
    hour = pl.col("timestamp").dt.convert_time_zone(NY).dt.hour()
    usual = pl.col("volume").shift(1).rolling_mean(VOLUME_DAYS).over(hour)
    return bars.sort("timestamp").select("timestamp", rel=pl.col("volume") / usual)


def volume_split(runs: list[PairRun], bars: dict[str, pl.DataFrame]) -> dict[str, float]:
    """Mean trade result (bps, after costs) by volume in the hour before entry."""
    trades = []
    for r in runs:
        rel = relative_volume(bars[r.instrument]).with_columns(
            entry_time=pl.col("timestamp").dt.cast_time_unit("us").dt.offset_by("1h"))
        trades.append(trade_log(r.result).select("entry_time", "net_return")
                      .join(rel.select("entry_time", "rel"), on="entry_time"))
    df = pl.concat(trades).drop_nulls().filter(pl.col("rel").is_finite())
    out = {}
    for name, part in (("busy", df.filter(pl.col("rel") >= 1)),
                       ("quiet", df.filter(pl.col("rel") < 1))):
        out[f"{name}_trades"] = part.height
        out[f"{name}_bps"] = part["net_return"].mean() * 1e4 if part.height else float("nan")
    return out


def pair_table(runs: list[PairRun]) -> pl.DataFrame:
    rows = []
    for r in runs:
        net, gross = r.result.net.numpy(), r.result.gross.numpy()
        years, ppy = _span(r.result.entry_times)
        rows.append({
            "pair": r.instrument, "gross_sharpe": sharpe_ratio(gross, ppy),
            "net_sharpe": sharpe_ratio(net, ppy),
            "gross_pct_yr": gross.sum() / years * 100, "net_pct_yr": net.sum() / years * 100,
            "cost_pct_yr": float(r.result.trading_cost.sum()) / years * 100,
            "trades": trade_log(r.result).height,
            "over_gap": r.carried_gap, "over_17h": r.carried_rollover,
        })
    return pl.DataFrame(rows)


def verdict_table(verdicts: list[Verdict]) -> pl.DataFrame:
    word = {True: "pass", False: "FAIL", None: "-"}
    return pl.DataFrame([{
        "rule": v.rule, "net_sharpe": v.sharpe, "gross_sharpe": v.gross_sharpe,
        "deflated_score": v.deflated, **{k: word[v.lines[k]] for k in LINES},
        "shifts_beaten": "-" if v.shifts_beaten is None else f"{v.shifts_beaten}/23",
        "verdict": "PASS" if v.passed else "FAIL",
    } for v in verdicts])


def log_study(verdict: Verdict, runs: list[PairRun], settings: Settings) -> str:
    """Log one rule to its own experiment and return the run id."""
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.create_run(_experiment_id(client, EXPERIMENT, settings),
                            run_name=verdict.rule, tags=git_state())
    run_id, now = run.info.run_id, int(time.time() * 1000)
    pooled = pool(runs)
    client.log_batch(run_id, params=_params({
        "rule": verdict.rule, "pairs": ",".join(r.instrument for r in runs),
        "slippage_bps": COSTS.slippage_bps, "commission_bps": COSTS.commission_bps,
        "use_spread": COSTS.use_spread, "passed": verdict.passed,
        "start": pooled["entry_time"][0], "end": pooled["entry_time"][-1],
        **{f"line_{k}": v for k, v in verdict.lines.items()},
    }), metrics=_metrics("", {
        "sharpe": verdict.sharpe, "gross_sharpe": verdict.gross_sharpe,
        "deflated": verdict.deflated, "shifts_beaten": verdict.shifts_beaten,
        **{f"sharpe_{r['pair']}": r["net_sharpe"] for r in pair_table(runs).to_dicts()},
    }, now))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "pooled_returns.csv"
        pooled.write_csv(path)
        client.log_artifact(run_id, str(path))
    client.set_terminated(run_id)
    return run_id


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-track", action="store_true", help="don't log to MLflow")
    args = p.parse_args(argv)
    settings = load_settings()

    bars = {pair: load_bars(pair, "1h", settings=settings) for pair in PAIRS}
    markets = {pair: Market.from_bars(b) for pair, b in bars.items()}
    runs = {rule: run_rule(rule, markets) for rule in RULES}
    verdicts = [judge(rule, markets) for rule in RULES]

    with pl.Config(tbl_rows=100, tbl_cols=-1, tbl_width_chars=250, float_precision=2,
                   tbl_hide_column_data_types=True, tbl_hide_dataframe_shape=True):
        print(verdict_table(verdicts))
        for v in verdicts:
            print(f"\n{v.rule}")
            print(pair_table(runs[v.rule]))
            if v.passed:
                split = volume_split(runs[v.rule], bars)
                print("Volume in the hour before entry (information only): " +
                      ", ".join(f"{k} {x:.2f}" for k, x in split.items()))
    if not args.no_track:
        for v in verdicts:
            print(f"logged {v.rule}: {log_study(v, runs[v.rule], settings)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
