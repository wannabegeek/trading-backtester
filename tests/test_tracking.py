import mlflow
import optuna
import pytest

from backtester.engine import CostModel
from backtester.optimise.runner import walk_forward
from backtester.optimise.search import EMACrossoverSpace
from backtester.tracking.mlflow_log import log_walk_forward, tracking_uri
from tests.test_optimise import market_4h

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture(scope="module")
def wf():
    return walk_forward(market_4h(3), EMACrossoverSpace(slow_min=10, slow_max=40), CostModel(),
                        train_years=1, validate_years=0.5, n_trials=4, seed=0, min_trades=1,
                        random_runs=5)


def test_tracking_uri_lives_under_data_root(settings):
    uri = tracking_uri(settings)
    assert uri.startswith("sqlite:///") and str(settings.data_root) in uri


def test_logs_parent_and_one_nested_run_per_fold(wf, settings):
    uri = tracking_uri(settings)
    run_id = log_walk_forward(wf, settings=settings, experiment="test_wf",
                              extra_params={"note": "unit test"})
    client = mlflow.MlflowClient(tracking_uri=uri)
    parent = client.get_run(run_id)
    p, m, tags = parent.data.params, parent.data.metrics, parent.data.tags
    assert p["instrument"] == "TEST" and p["strategy"] == "ema_crossover"
    assert p["n_trials"] == "4" and p["note"] == "unit test"
    assert p["gap_bars"] == "40"
    assert m["n_folds"] == len(wf.folds)
    assert m["trials_total"] == 4 * len(wf.folds)
    assert "oos_sharpe" in m and "bh_oos_sharpe" in m
    assert "git_commit" in tags

    children = client.search_runs(
        [parent.info.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{run_id}'")
    assert len(children) == len(wf.folds)
    child = children[0].data
    assert {"val_sharpe", "train_sharpe", "bh_val_sharpe", "strategy_percentile"} <= set(
        child.metrics)
    assert {"fold", "train_start", "validate_end", "slow_period", "fast_period",
            "opt_slow_period", "opt_fast_ratio"} <= set(child.params)
    fold = wf.folds[int(child.params["fold"])]
    assert float(child.params["opt_slow_period"]) == fold.best_params["slow_period"]

    artifacts = {a.path for a in client.list_artifacts(run_id)}
    assert {"folds.csv", "oos_returns.csv", "trials.csv"} <= artifacts
    assert {"deflated_sharpe", "expected_max_sharpe"} <= set(child.metrics)
    assert "oos_psr" in m


def test_runner_keeps_every_trial_and_deflates_each_fold(wf):
    f = wf.folds[0]
    assert f.trials_table.height == f.trials == 4
    assert {"fold", "trial", "state", "slow_period", "fast_ratio", "sharpe",
            "trades"} <= set(f.trials_table.columns)
    assert set(f.trials_table["state"]) <= {"complete", "pruned"}
    assert 0 <= f.deflation["deflated_sharpe"] <= 1
    assert f.deflation["trials"] == 4
    assert f.deflation["sharpe"] == pytest.approx(f.train["sharpe"])
    assert wf.trials_frame().height == wf.trials_total
