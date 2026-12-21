"""Log walk-forward runs to MLflow.

One parent run per walk-forward, holding the set-up, the stitched
out-of-sample metrics, the total trial count and the git commit; one nested
run per fold with its dates, chosen parameters and train / validate /
baseline metrics and deflated Sharpe ratio. Artifacts: folds.csv,
oos_returns.csv and trials.csv (every Optuna trial). The tracking store is
a SQLite file under the data root (git-ignored), browsable with:

    mlflow ui --backend-store-uri sqlite:///<data_root>/mlflow/mlflow.db
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import polars as pl
from mlflow.entities import Metric, Param, RunTag

from backtester.config import PROJECT_ROOT, Settings, load_settings
from backtester.optimise.runner import FoldResult, WalkForwardResult


def tracking_dir(settings: Settings) -> Path:
    return settings.data_root / "mlflow"


def tracking_uri(settings: Settings) -> str:
    return f"sqlite:///{tracking_dir(settings).resolve() / 'mlflow.db'}"


def git_state() -> dict[str, str]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"git_commit": git("rev-parse", "HEAD") or "unknown",
            "git_dirty": str(bool(git("status", "--porcelain")))}


def _metrics(prefix: str, values: dict[str, float], ts: int) -> list[Metric]:
    return [Metric(f"{prefix}{k}", float(v), ts, 0) for k, v in values.items()
            if v is not None and math.isfinite(float(v))]


def _params(values: dict[str, Any]) -> list[Param]:
    return [Param(k, str(v)) for k, v in values.items()]


def _experiment_id(client: mlflow.MlflowClient, name: str, settings: Settings) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    artifacts = tracking_dir(settings).resolve() / "artifacts" / name
    return client.create_experiment(name, artifact_location=artifacts.as_uri())


def _day(t) -> str:
    return str(t.astype("datetime64[D]"))


def _fold_row(f: FoldResult) -> dict[str, Any]:
    return {
        "fold": f.fold.index,
        "train_start": _day(f.train_times[0]), "train_end": _day(f.train_times[1]),
        "validate_start": _day(f.validate_times[0]), "validate_end": _day(f.validate_times[1]),
        **f.params, "trials": f.trials, "pruned": f.pruned,
        **{f"train_{k}": v for k, v in f.train.items()},
        **{f"val_{k}": v for k, v in f.validate.items()},
        **{f"bh_val_{k}": v for k, v in f.buy_hold.items()},
        **f.random,
        **_deflation(f),
    }


def _deflation(f: FoldResult) -> dict[str, float]:
    d = f.deflation
    return {k: d[k] for k in ("expected_max_sharpe", "deflated_sharpe") if k in d}


def log_walk_forward(wf: WalkForwardResult, *, settings: Settings | None = None,
                     experiment: str = "walk_forward",
                     extra_params: dict[str, Any] | None = None) -> str:
    """Log ``wf`` and return the parent run id."""
    settings = settings or load_settings()
    tracking_dir(settings).mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    exp_id = _experiment_id(client, experiment, settings)
    now = int(time.time() * 1000)
    git = git_state()

    first, last = wf.folds[0], wf.folds[-1]
    parent = client.create_run(exp_id, run_name=f"{wf.instrument} {wf.timeframe} {wf.strategy}"
                               + (" (gradient)" if wf.search.method == "gradient" else ""),
                               tags={"strategy": wf.strategy, "method": wf.search.method, **git})
    pid = parent.info.run_id
    client.log_batch(pid, params=_params({
        "instrument": wf.instrument, "timeframe": wf.timeframe, "strategy": wf.strategy,
        **{f"space_{k}": v for k, v in wf.space.items()},
        "commission_bps": wf.costs.commission_bps, "slippage_bps": wf.costs.slippage_bps,
        "swap_long_annual": wf.costs.swap_long_annual,
        "swap_short_annual": wf.costs.swap_short_annual, "use_spread": wf.costs.use_spread,
        "train_years": wf.train_years, "validate_years": wf.validate_years,
        "gap_bars": wf.gap_bars, "anchored": wf.anchored, **wf.search.describe(),
        "seed": wf.seed, "min_trades": wf.min_trades, "random_runs": wf.random_runs,
        "data_start": _day(first.train_times[0]), "oos_start": _day(first.validate_times[0]),
        "oos_end": _day(last.validate_times[1]),
        **(extra_params or {}),
    }), metrics=[
        Metric("n_folds", len(wf.folds), now, 0),
        Metric("trials_total", wf.trials_total, now, 0),
        *_metrics("oos_", wf.oos_summary, now),
        *_metrics("bh_oos_", wf.buy_hold_oos_summary, now),
    ])

    for f in wf.folds:
        row = _fold_row(f)
        child = client.create_run(exp_id, run_name=f"fold {f.fold.index}",
                                  tags={"mlflow.parentRunId": pid, "strategy": wf.strategy,
                                        **git})
        params = {k: row[k] for k in ("fold", "train_start", "train_end", "validate_start",
                                      "validate_end", "trials", "pruned")}
        params.update(f.params)
        # Optuna's exact values, so a replay reproduces the fold bit for bit.
        params.update({f"opt_{k}": repr(float(v)) for k, v in f.best_params.items()})
        client.log_batch(child.info.run_id, params=_params(params), metrics=[
            *_metrics("train_", f.train, now), *_metrics("val_", f.validate, now),
            *_metrics("bh_val_", f.buy_hold, now), *_metrics("", f.random, now),
            *_metrics("", _deflation(f), now),
        ], tags=[RunTag("fold", str(f.fold.index))])
        client.set_terminated(child.info.run_id)

    with tempfile.TemporaryDirectory() as tmp:
        folds_csv = Path(tmp) / "folds.csv"
        pl.DataFrame([_fold_row(f) for f in wf.folds]).write_csv(folds_csv)
        oos_csv = Path(tmp) / "oos_returns.csv"
        pl.DataFrame({
            "entry_time": wf.oos.entry_times, "position": wf.oos.positions.numpy(),
            "net_return": wf.oos.net.numpy(),
        }).write_csv(oos_csv)
        client.log_artifact(pid, str(folds_csv))
        if any(f.trials_table is not None for f in wf.folds):
            trials_csv = Path(tmp) / "trials.csv"
            wf.trials_frame().write_csv(trials_csv)
            client.log_artifact(pid, str(trials_csv))
        client.log_artifact(pid, str(oos_csv))
    client.set_terminated(pid)
    return pid
