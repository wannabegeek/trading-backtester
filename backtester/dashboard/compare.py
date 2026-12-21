"""Rank walk-forward runs against each other, on out-of-sample results only.

Every configuration you try (another timeframe, long-only, a different
search range...) is one more attempt at the same out-of-sample years, so
the best of many runs is flattered just as the best of many Optuna trials
is. The table therefore deflates each run's out-of-sample Sharpe by the
number of runs logged so far.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from backtester.dashboard.replay import RunInfo, load_artifact_csv
from backtester.metrics.deflated import expected_max_sharpe, probabilistic_sharpe, return_moments


def oos_stats(run: RunInfo) -> dict[str, float] | None:
    """Per-period moments and bars per year of a run's stitched out-of-sample returns."""
    oos = load_artifact_csv(run, "oos_returns.csv")
    if oos is None or oos.height < 3:
        return None
    t = oos["entry_time"]
    if t.dtype == pl.String:
        t = t.str.to_datetime(time_unit="us")
    t = t.cast(pl.Datetime("us")).to_numpy()
    years = (t[-1] - t[0]) / np.timedelta64(1, "s") / (365.25 * 86400)
    m = return_moments(oos["net_return"].to_numpy())
    return {**m, "periods_per_year": (oos.height - 1) / years if years > 0 else float("nan")}


def _setup(p: dict[str, str]) -> str:
    """The run's set-up in a line: windows, sides, and the search ranges."""
    bits = [f"{float(p.get('train_years', 'nan')):g}y train / "
            f"{float(p.get('validate_years', 'nan')):g}y validate"]
    if p.get("anchored") == "True":
        bits.append("anchored")
    bits.append("long only" if p.get("space_long_only") == "True" else "long/short")
    space = {k[len("space_"):]: v for k, v in p.items() if k.startswith("space_")}
    for key, value in space.items():
        if key.endswith("_min") and f"{key[:-4]}_max" in space:
            bits.append(f"{key[:-4].replace('_', ' ')} {float(value):g}-"
                        f"{float(space[key[:-4] + '_max']):g}")
        elif value == "True" and key != "long_only":
            bits.append(key.replace("_", " "))
    return ", ".join(bits)


def compare_table(runs: list[RunInfo], stats: dict[str, dict[str, float] | None]) -> pl.DataFrame:
    """One row per run, best out-of-sample Sharpe first.

    ``stats`` maps run id to ``oos_stats``. The deflation uses every run in
    ``runs``: N = their count, and the spread of their annualised Sharpes.
    """
    annual = {r.run_id: r.metrics.get("oos_sharpe", float("nan")) for r in runs}
    sr0 = luck_threshold(runs)
    rows: list[dict[str, Any]] = []
    for r in runs:
        s = stats.get(r.run_id)
        psr = dsr = float("nan")
        if s and math.isfinite(s["periods_per_year"]):
            root = math.sqrt(s["periods_per_year"])
            psr = probabilistic_sharpe(s["sharpe"], 0.0, s["n"], s["skew"], s["kurtosis"])
            dsr = probabilistic_sharpe(s["sharpe"], sr0 / root, s["n"], s["skew"],
                                       s["kurtosis"])
        m = r.metrics
        rows.append({
            "run_id": r.run_id, "Logged": r.label.split(" · ")[0],
            "Instrument": r.instrument, "Timeframe": r.timeframe, "Strategy": r.strategy,
            "Method": r.method, "Setup": _setup(r.params),
            "OOS from": r.params.get("oos_start", ""), "OOS to": r.params.get("oos_end", ""),
            "Folds": int(m.get("n_folds", 0)), "Trials": int(m.get("trials_total", 0)),
            "OOS Sharpe": annual[r.run_id], "P(Sharpe > 0)": psr,
            "Deflated": dsr,
            "Buy-and-hold Sharpe": m.get("bh_oos_sharpe", float("nan")),
            "OOS return": m.get("oos_total_return", float("nan")),
            "Max drawdown": m.get("oos_max_drawdown", float("nan")),
        })
    df = pl.DataFrame(rows, infer_schema_length=None)
    return df.with_columns(pl.col(pl.Float64).fill_nan(None)).sort(
        "OOS Sharpe", descending=True, nulls_last=True)


def luck_threshold(runs: list[RunInfo]) -> float:
    """The annualised Sharpe the best of these runs would show by luck alone."""
    finite = [r.metrics["oos_sharpe"] for r in runs
              if math.isfinite(r.metrics.get("oos_sharpe", float("nan")))]
    var = float(np.var(finite, ddof=1)) if len(finite) > 1 else 0.0
    return expected_max_sharpe(len(runs), var)
