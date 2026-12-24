"""Pooled out-of-sample summary: one record per strategy and set-up, across pairs.

Patterns at zones trade rarely, so each pair's record alone says little. The
latest run for each pair is combined into an equal-weight portfolio (bar times
aligned, a pair that is not trading contributes zero) and judged as one record.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import torch

from backtester.dashboard.compare import _setup, fixed_params, luck_threshold
from backtester.engine import BacktestResult
from backtester.metrics.deflated import probabilistic_sharpe, return_moments
from backtester.tracking.runs import RunInfo, load_artifact_csv

UNIVERSE = 7  # the FX majors studied: a candidate must be positive on most of them

Key = tuple[str, str, str, str, str]  # strategy, method, timeframe, setup, params
NAN = float("nan")


def pool_key(run: RunInfo) -> Key:
    """Runs pool together when strategy, method, timeframe, the searched ranges and every
    fixed setting (bar ``bars_per_day``, which the timeframe sets) agree."""
    return (run.strategy, run.method, run.timeframe, _setup(run.params),
            fixed_params(run.params))


def latest_per_pair(runs: list[RunInfo]) -> dict[Key, list[RunInfo]]:
    """For each key, the newest run of each instrument."""
    newest: dict[tuple[Key, str], RunInfo] = {}
    for r in runs:
        k = (pool_key(r), r.instrument)
        if k not in newest or r.start_time > newest[k].start_time:
            newest[k] = r
    out: dict[Key, list[RunInfo]] = {}
    for (key, _), r in sorted(newest.items(), key=lambda kv: kv[0][1]):
        out.setdefault(key, []).append(r)
    return out


def _oos(run: RunInfo) -> pl.DataFrame | None:
    df = load_artifact_csv(run, "oos_returns.csv")
    if df is None:
        return None
    t = df["entry_time"]
    if t.dtype == pl.String:
        t = t.str.to_datetime(time_unit="us")
    t = t.cast(pl.Datetime("us"))
    if t.dtype.time_zone is not None:
        t = t.dt.replace_time_zone(None)
    return pl.DataFrame({"entry_time": t, f"net_{run.instrument}": df["net_return"]})


def pooled_returns(runs: list[RunInfo]) -> pl.DataFrame:
    """Per-pair net returns on a common time axis, and their equal-weight mean as ``net``."""
    loaded = [(r, _oos(r)) for r in runs]
    frames = [f for _, f in loaded if f is not None]
    if not frames:
        return pl.DataFrame({"entry_time": [], "net": []},
                            schema={"entry_time": pl.Datetime("us"), "net": pl.Float64})
    df = frames[0]
    for f in frames[1:]:
        df = df.join(f, on="entry_time", how="full", coalesce=True)
    # a run without returns stays in the divisor as a pair that never traded
    df = df.with_columns([pl.lit(0.0).alias(f"net_{r.instrument}")
                          for r, f in loaded if f is None])
    pair_cols = [c for c in df.columns if c != "entry_time"]
    df = df.with_columns(pl.col(pair_cols).fill_null(0.0)).sort("entry_time")
    return df.with_columns((pl.sum_horizontal(pair_cols) / len(pair_cols)).alias("net"))


def _periods_per_year(times: np.ndarray) -> float:
    if len(times) < 2:
        return NAN
    years = (times[-1] - times[0]) / np.timedelta64(1, "s") / (365.25 * 86400)
    return (len(times) - 1) / years if years > 0 else NAN


def _beats_random(run: RunInfo) -> float:
    folds = load_artifact_csv(run, "folds.csv")
    if folds is None or "strategy_percentile" not in folds.columns:
        return NAN
    v = folds["strategy_percentile"].drop_nulls().drop_nans()
    return float(v.mean()) if len(v) else NAN


def pooled_summary(runs: list[RunInfo], all_runs: list[RunInfo]) -> dict[str, Any]:
    """The pooled record of ``runs``; ``all_runs`` (every logged run) sets the luck threshold."""
    df = pooled_returns(runs)
    pairs = len(runs)
    out: dict[str, Any] = {
        "pairs": pairs, "sharpe": NAN, "psr": NAN, "deflated": NAN,
        "trades": int(sum(r.metrics.get("oos_trades", 0) for r in runs)),
        "beats_random": NAN,
        "positive_pairs": sum(r.metrics.get("oos_sharpe", NAN) > 0 for r in runs),
    }
    percentiles = [p for p in (_beats_random(r) for r in runs) if math.isfinite(p)]
    if percentiles:
        out["beats_random"] = float(np.mean(percentiles))
    if df.height >= 3:
        ppy = _periods_per_year(df["entry_time"].to_numpy())
        m = return_moments(df["net"].to_numpy())
        if math.isfinite(ppy):
            root = math.sqrt(ppy)
            bench = luck_threshold(all_runs) / root
            out["sharpe"] = m["sharpe"] * root
            out["psr"] = probabilistic_sharpe(m["sharpe"], 0.0, m["n"], m["skew"], m["kurtosis"])
            out["deflated"] = probabilistic_sharpe(m["sharpe"], bench, m["n"], m["skew"],
                                                   m["kurtosis"])
    out["candidate"] = bool(out["deflated"] >= 0.95 and out["positive_pairs"] > pairs / 2
                            and out["positive_pairs"] > UNIVERSE / 2)
    return out


def pooled_table(all_runs: list[RunInfo]) -> pl.DataFrame:
    """One row per strategy / method / timeframe / set-up, best deflated Sharpe first."""
    rows = []
    for key, runs in latest_per_pair(all_runs).items():
        s = pooled_summary(runs, all_runs)
        rows.append({
            "Strategy": key[0], "Method": key[1], "Timeframe": key[2], "Setup": key[3],
            "Params": key[4],
            "Pairs": f"{s['pairs']} of {UNIVERSE}", "Positive pairs": s["positive_pairs"],
            "Pooled Sharpe": s["sharpe"], "P(Sharpe > 0)": s["psr"], "Deflated": s["deflated"],
            "Trades": s["trades"], "Beats random": s["beats_random"],
            "Candidate": s["candidate"],
        })
    if not rows:
        return pl.DataFrame()
    df = pl.DataFrame(rows, infer_schema_length=None)
    return df.with_columns(pl.col(pl.Float64).fill_nan(None)).sort(
        "Deflated", descending=True, nulls_last=True)


def pair_table(runs: list[RunInfo]) -> pl.DataFrame:
    """Each pair's own out-of-sample record."""
    return pl.DataFrame([{
        "Instrument": r.instrument, "OOS Sharpe": r.metrics.get("oos_sharpe", NAN),
        "Trades": int(r.metrics.get("oos_trades", 0)), "Beats random": _beats_random(r),
        "run_id": r.run_id,
    } for r in runs], infer_schema_length=None).with_columns(
        pl.col(pl.Float64).fill_nan(None))


def pooled_result(df: pl.DataFrame) -> BacktestResult:
    """The pooled ``net`` column as a zero-cost result, for the equity chart."""
    net = torch.tensor(df["net"].to_numpy(), dtype=torch.float64)
    z = torch.zeros_like(net)
    return BacktestResult(
        positions=z, gross=net, trading_cost=z, financing=z, net=net,
        entry_times=df["entry_time"].to_numpy(), entry_prices=torch.ones_like(net),
        periods_per_year=_periods_per_year(df["entry_time"].to_numpy()))
