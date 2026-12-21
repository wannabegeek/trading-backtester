import json

import numpy as np
import optuna
import pytest
import torch

from backtester import reserve
from backtester.config import load_settings
from backtester.data import load_bars
from backtester.data.resample import resample
from backtester.data.schema import Timeframe
from backtester.data.store import BarStore
from backtester.engine import CostModel, Market
from backtester.metrics import summary
from backtester.optimise.runner import walk_forward
from backtester.optimise.search import EMACrossoverSpace
from backtester.optimise.walkforward import reserve_fold, walk_forward_folds
from backtester.tracking.mlflow_log import log_walk_forward
from backtester.tracking.runs import find_run, load_artifact_csv
from tests.test_dashboard import synthetic_hourly

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_env(root):
    """3 years of synthetic EURUSD with the cutoff 6 months before the end, and
    one walk-forward run logged on the data before it."""
    toml = root / "settings.toml"
    toml.write_text(f'[data]\nroot = "{root / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2021-07-01T00:00:00Z"\n'
                    f'access_log = "{root / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    hourly = synthetic_hourly()
    store = BarStore(settings.data_root)
    store.write(hourly)
    store.write(resample(hourly, Timeframe.H4))
    market = Market.from_bars(load_bars("EURUSD", "4h", settings=settings))
    wf = walk_forward(market, EMACrossoverSpace(slow_min=10, slow_max=60), CostModel(),
                      train_years=1, validate_years=0.5, n_trials=6, seed=0, min_trades=1,
                      random_runs=5)
    run_id = log_walk_forward(wf, settings=settings,
                              extra_params={"bars_start": "none", "bars_end": "none"})
    return {"settings": settings, "wf": wf, "run_id": run_id, "market": market}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    return make_env(tmp_path_factory.mktemp("reserve"))


@pytest.fixture(scope="module")
def tested(env):
    """The run, tested once on the reserve and logged."""
    run = find_run(env["settings"], env["run_id"][:8])
    test = reserve.run_reserve_test(run, env["settings"])
    rid = reserve.log_reserve_test(test, env["settings"])
    return {**env, "run": run, "test": test, "reserve_run_id": rid}


def access_log(settings):
    path = settings.holdout.access_log
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


# ---- the fold -------------------------------------------------------------------

def test_reserve_fold_trains_like_a_walk_forward_fold():
    t = np.datetime64("2020-01-06", "us") + np.arange(5000) * np.timedelta64(4, "h")
    cutoff = np.datetime64("2021-07-01", "us")
    f = reserve_fold(t, cutoff, train_years=1, gap_bars=30, index=7)
    (a, b), (r0, r1) = f.train, f.validate
    assert f.index == 7 and r1 == len(t)
    assert t[r0] >= cutoff > t[r0 - 1]
    assert r0 - b == 30
    # the same lengths a walk-forward fold would use
    wf = walk_forward_folds(t, 1, 0.5, 30)[0]
    assert abs((b - a) - (wf.train[1] - wf.train[0])) <= 1
    assert reserve_fold(t, cutoff, 1, 30, anchored=True).train[0] == 0


def test_reserve_fold_needs_enough_history():
    t = np.datetime64("2021-01-04", "us") + np.arange(3000) * np.timedelta64(4, "h")
    with pytest.raises(ValueError, match="not enough history"):
        reserve_fold(t, np.datetime64("2021-07-01", "us"), 1, 30)


# ---- planning touches nothing -----------------------------------------------------

def test_plan_does_not_load_the_reserve(env):
    run = find_run(env["settings"], env["run_id"])
    before = access_log(env["settings"])
    p = reserve.plan(run, env["settings"])
    assert access_log(env["settings"]) == before
    assert p.reserve_start == "2021-07-01" and p.attempt == 1
    assert p.train_dates[1] < "2021-07-01"


def test_cli_without_confirm_only_prints_the_plan(env, monkeypatch, capsys):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["settings"].data_root.parent /
                                                  "settings.toml"))
    before = access_log(env["settings"])
    assert reserve.main([env["run_id"][:8]]) == 0
    out = capsys.readouterr().out
    assert "Nothing has been run" in out and "re-tune on" in out
    assert access_log(env["settings"]) == before


# ---- the test itself ----------------------------------------------------------------

def test_reserve_test_trades_only_reserve_bars(tested):
    f = tested["test"].result
    cutoff = np.datetime64("2021-07-01", "us")
    assert f.validate_times[0] >= cutoff and f.train_times[1] < cutoff
    assert (f.validate_result.entry_times > cutoff).all()
    assert tested["test"].attempt == 1 and f.trials == 6


def test_reserve_access_is_logged_with_a_reason(tested):
    entries = access_log(tested["settings"])
    assert entries and "reserve test 1 of walk-forward run" in entries[-1]["reason"]
    assert entries[-1]["end"] is None


def test_reserve_test_reuses_the_runs_set_up(tested):
    """Same procedure as a fold: the next fold index's seed, the run's trial count."""
    f, wf = tested["test"].result, tested["wf"]
    assert f.fold.index == len(wf.folds)
    assert set(f.best_params) == set(wf.folds[0].best_params)


def test_a_second_test_is_refused_without_a_reason(tested):
    with pytest.raises(reserve.ReserveAlreadyTested, match="already been tested"):
        reserve.run_reserve_test(tested["run"], tested["settings"])
    with pytest.raises(reserve.ReserveAlreadyTested):
        reserve.run_reserve_test(tested["run"], tested["settings"], again="   ")


def test_logged_returns_rebuild_the_result(tested):
    rr = reserve.list_reserve_tests(tested["settings"])[0]
    assert rr.run_id == tested["reserve_run_id"]
    assert rr.params["walk_forward_run"] == tested["run_id"]
    assert rr.metrics["attempt"] == 1
    df = load_artifact_csv(rr, "reserve_returns.csv")
    strat, bh = reserve.frame_results(df, float(rr.params["periods_per_year"]))
    f = tested["test"].result
    torch.testing.assert_close(strat.net, f.validate_result.net.double())
    torch.testing.assert_close(bh.net, f.buy_hold_result.net.double())
    assert summary(strat)["sharpe"] == pytest.approx(rr.metrics["reserve_sharpe"])
    assert load_artifact_csv(rr, "trades.csv") is not None


def test_second_attempt_with_a_reason_is_numbered(tmp_path):
    env = make_env(tmp_path)
    run = find_run(env["settings"], env["run_id"])
    reserve.log_reserve_test(reserve.run_reserve_test(run, env["settings"]), env["settings"])
    again = reserve.run_reserve_test(run, env["settings"], again="fixed a cost bug")
    assert again.attempt == 2 and again.reason == "fixed a cost bug"
    reserve.log_reserve_test(again, env["settings"])
    tests = reserve.previous_tests(env["settings"], "EURUSD", "4h", "ema_crossover")
    assert [t.params["attempt"] for t in tests] == ["1", "2"]
    assert tests[1].params["again_reason"] == "fixed a cost bug"
    assert "again because: fixed a cost bug" in access_log(env["settings"])[-1]["reason"]


# ---- dashboard ----------------------------------------------------------------------

def test_report_rebuilds_from_the_log_alone(tested):
    from backtester.dashboard.reserve import load_report, tests_for, tests_table
    mine, same = tests_for(tested["settings"], tested["run"])
    assert len(mine) == len(same) == 1
    before = access_log(tested["settings"])
    rep = load_report(mine[0])
    assert access_log(tested["settings"]) == before       # no reserve bars loaded
    assert rep.warnings == [] and rep.attempt == 1
    assert rep.summary["sharpe"] == pytest.approx(tested["test"].result.validate["sharpe"])
    assert rep.validate_summary["sharpe"] == pytest.approx(tested["wf"].oos_summary["sharpe"])
    assert rep.trades.height == tested["test"].result.validate["trades"]
    assert tests_table(same)["Attempt"].to_list() == [1]


def _page(env, monkeypatch, page):
    from streamlit.testing.v1 import AppTest

    from tests.test_dashboard import APP
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["settings"].data_root.parent /
                                                  "settings.toml"))
    at = AppTest.from_file(str(APP / "views" / page), default_timeout=60)
    at.session_state["run_id"] = env["run_id"]
    at.run()
    assert not at.exception, at.exception
    return at


def test_reserve_page_before_any_test(tmp_path, monkeypatch):
    env = make_env(tmp_path)
    at = _page(env, monkeypatch, "reserve.py")
    assert any("--confirm" in c.value for c in at.code)
    assert not at.get("plotly_chart")


def test_reserve_page_and_metrics_column_after_a_test(tested, monkeypatch):
    at = _page(tested, monkeypatch, "reserve.py")
    assert len(at.get("plotly_chart")) == 2
    assert at.metric[0].label == "Reserve Sharpe"
    at = _page(tested, monkeypatch, "metrics.py")
    table = at.dataframe[0].value
    assert table.columns.tolist()[:4] == ["Metric", "Train", "Validate", "Reserve"]
    assert at.metric[2].value == f"{tested['test'].result.validate['sharpe']:.2f}"
