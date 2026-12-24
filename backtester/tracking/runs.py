"""Find logged runs in the MLflow store and read back what they logged."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime

import mlflow
import polars as pl

from backtester.config import Settings
from backtester.engine import CostModel
from backtester.tracking.mlflow_log import tracking_dir, tracking_uri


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
    def method(self) -> str:
        return self.params.get("method", "optuna")

    @property
    def label(self) -> str:
        when = datetime.fromtimestamp(self.start_time / 1000, UTC).strftime("%Y-%m-%d %H:%M")
        sr = self.metrics.get("oos_sharpe", float("nan"))
        how = " (gradient)" if self.method == "gradient" else ""
        return (f"{when} · {self.instrument} {self.timeframe} {self.strategy}{how} · "
                f"{int(self.metrics.get('n_folds', 0))} folds · OOS Sharpe {sr:.2f}")


def _client(settings: Settings) -> mlflow.MlflowClient:
    return mlflow.MlflowClient(tracking_uri=tracking_uri(settings))


PAGE_SIZE = 1000


def list_runs(settings: Settings, experiment: str = "walk_forward") -> list[RunInfo]:
    """Walk-forward (parent) runs, newest first. Empty if nothing is logged yet."""
    if not (tracking_dir(settings) / "mlflow.db").exists():
        return []  # don't create an empty tracking store just by looking
    client = _client(settings)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        return []
    # Page through everything: fold child runs share the experiment, so one capped page
    # would silently drop the older parent runs.
    runs, token = [], None
    while True:
        page = client.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"],
                                  max_results=PAGE_SIZE, page_token=token)
        runs += page
        token = page.token
        if not token:
            break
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


def find_run(settings: Settings, run_id: str) -> RunInfo:
    """The walk-forward run whose id is, or starts with, ``run_id``."""
    matches = [r for r in list_runs(settings) if r.run_id.startswith(run_id)]
    if len(matches) != 1:
        raise ValueError(f"{'no' if not matches else 'more than one'} walk-forward run "
                         f"matches {run_id!r}")
    return matches[0]


def logged_bool(v: str) -> bool:
    return v == "True"


def logged_opt(v: str | None) -> str | None:
    return None if v in (None, "", "none") else v


def costs_from_logged(p: dict[str, str]) -> CostModel:
    return CostModel(float(p["commission_bps"]), float(p["slippage_bps"]),
                     float(p["swap_long_annual"]), float(p["swap_short_annual"]),
                     logged_bool(p["use_spread"]))


def search_from_logged(p: dict[str, str]):
    """The run's search settings (runs logged before the gradient route used Optuna)."""
    from backtester.optimise.runner import SearchSettings
    if p.get("method", "optuna") == "gradient":
        return SearchSettings("gradient", restarts=int(p["restarts"]), steps=int(p["steps"]),
                              lr=float(p["lr"]))
    return SearchSettings("optuna", n_trials=int(p["n_trials"]))
