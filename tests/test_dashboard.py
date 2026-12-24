import math
from pathlib import Path

import numpy as np
import optuna
import polars as pl
import pytest
import torch
from streamlit.testing.v1 import AppTest

from backtester.config import load_settings
from backtester.dashboard import charts
from backtester.dashboard.compare import compare_table, luck_threshold, oos_stats
from backtester.dashboard.replay import indicator_lines, list_runs, replay_run
from backtester.data import load_bars
from backtester.data.resample import resample
from backtester.data.schema import BAR_SCHEMA, Timeframe
from backtester.data.store import BarStore
from backtester.engine import CostModel, Market
from backtester.optimise.runner import walk_forward
from backtester.optimise.search import EMACrossoverSpace
from backtester.tracking.mlflow_log import log_walk_forward
from tests.test_engine import make_market

optuna.logging.set_verbosity(optuna.logging.WARNING)
APP = Path(__file__).resolve().parent.parent / "app"


def synthetic_hourly(start="2019-01-07", years=3.0, seed=5) -> pl.DataFrame:
    n = int(years * 365.25 * 24)
    rng = np.random.default_rng(seed)
    mid = 1.1 * np.exp(np.cumsum(rng.normal(0, 0.0012, n)))
    ts = np.datetime64(start, "us") + np.arange(n) * np.timedelta64(1, "h")
    half = 0.00005
    df = pl.DataFrame({
        "instrument": "EURUSD", "timeframe": "1h",
        "timestamp": pl.Series(ts).dt.replace_time_zone("UTC"),
        "bid_open": mid - half, "bid_high": mid * 1.001 - half,
        "bid_low": mid * 0.999 - half, "bid_close": mid - half,
        "ask_open": mid + half, "ask_high": mid * 1.001 + half,
        "ask_low": mid * 0.999 + half, "ask_close": mid + half,
        "volume": 100.0, "source": "dukascopy",
    })
    return df.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """A data store with 3 years of synthetic EURUSD, and one logged walk-forward."""
    root = tmp_path_factory.mktemp("dash")
    toml = root / "settings.toml"
    toml.write_text(f'[data]\nroot = "{root / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{root / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    store = BarStore(settings.data_root)
    hourly = synthetic_hourly()
    store.write(hourly)
    for tf in (Timeframe.H4, Timeframe.D1):
        store.write(resample(hourly, tf))
    market = Market.from_bars(load_bars("EURUSD", "4h", settings=settings))
    wf = walk_forward(market, EMACrossoverSpace(slow_min=10, slow_max=60), CostModel(),
                      train_years=1, validate_years=0.5, n_trials=6, seed=0, min_trades=1,
                      random_runs=5)
    run_id = log_walk_forward(wf, settings=settings, experiment="walk_forward",
                              extra_params={"bars_start": "none", "bars_end": "none"})
    return {"toml": toml, "settings": settings, "wf": wf, "run_id": run_id}


# ---- runs and replay ------------------------------------------------------------

def test_list_runs_finds_the_parent_run_only(env):
    runs = list_runs(env["settings"])
    assert [r.run_id for r in runs] == [env["run_id"]]
    r = runs[0]
    assert (r.instrument, r.timeframe, r.strategy) == ("EURUSD", "4h", "ema_crossover")
    assert "EURUSD 4h" in r.label


def test_list_runs_pages_past_the_fold_child_runs(env, monkeypatch):
    from backtester.tracking import runs as runs_mod
    monkeypatch.setattr(runs_mod, "PAGE_SIZE", 2)  # fewer than the fold runs logged
    assert [r.run_id for r in list_runs(env["settings"])] == [env["run_id"]]


def test_replay_reproduces_the_logged_run(env):
    wf = env["wf"]
    rep = replay_run(list_runs(env["settings"])[0], env["settings"])
    assert rep.warnings == []
    assert len(rep.folds) == len(wf.folds)
    for got, want in zip(rep.folds, wf.folds, strict=True):
        assert got.fold == want.fold
        torch.testing.assert_close(got.validate.net, want.validate_result.net)
        assert got.validate_summary["sharpe"] == pytest.approx(want.validate["sharpe"])
        assert got.train_summary["sharpe"] == pytest.approx(want.train["sharpe"])
    torch.testing.assert_close(rep.oos.net, wf.oos.net)
    assert rep.oos_summary["sharpe"] == pytest.approx(wf.oos_summary["sharpe"])


def test_replay_loads_the_trials(env):
    rep = replay_run(list_runs(env["settings"])[0], env["settings"])
    assert rep.trials is not None and rep.trials.height == env["wf"].trials_total
    assert rep.space is not None and rep.space.slow_max == 60


def test_compare_ranks_runs_and_deflates_by_their_number(env):
    runs = list_runs(env["settings"])
    stats = {r.run_id: oos_stats(r) for r in runs}
    s = stats[runs[0].run_id]
    assert s["n"] == env["wf"].oos.net.shape[0]
    assert s["periods_per_year"] == pytest.approx(env["wf"].oos.periods_per_year, rel=0.01)
    t = compare_table(runs, stats)
    row = t.row(0, named=True)
    assert row["run_id"] == env["run_id"]
    assert row["OOS Sharpe"] == pytest.approx(env["wf"].oos_summary["sharpe"])
    assert row["P(Sharpe > 0)"] == pytest.approx(env["wf"].oos_summary["psr"])
    # one run: nothing to deflate for
    assert luck_threshold(runs) == 0.0
    assert row["Deflated"] == pytest.approx(row["P(Sharpe > 0)"])


def test_compare_luck_threshold_grows_with_more_runs(env):
    from dataclasses import replace
    base = list_runs(env["settings"])[0]
    many = [replace(base, run_id=str(i), metrics={**base.metrics, "oos_sharpe": v})
            for i, v in enumerate([-0.5, 0.1, 0.3, 0.9, -0.2, 0.4])]
    assert luck_threshold(many) > luck_threshold(many[:2]) > 0
    t = compare_table(many, {})
    assert t["OOS Sharpe"].to_list() == sorted(t["OOS Sharpe"].to_list(), reverse=True)


def test_replay_warns_when_data_has_changed(env, tmp_path):
    # Same run, but the store now holds different prices.
    toml = tmp_path / "settings.toml"
    toml.write_text(env["toml"].read_text().replace(
        str(env["settings"].data_root), str(tmp_path / "data")))
    other = load_settings(toml)
    store = BarStore(other.data_root)
    hourly = synthetic_hourly(seed=99)
    store.write(hourly)
    store.write(resample(hourly, Timeframe.H4))
    run = list_runs(env["settings"])[0]
    rep = replay_run(run, other)
    assert any("differs from the logged" in w for w in rep.warnings)


def test_indicator_lines_warm_up_on_earlier_bars():
    m = make_market(list(np.linspace(1.0, 2.0, 400)))
    from backtester.strategies import EMACrossover
    s = EMACrossover(5, 20)
    lines = indicator_lines(s, m, 200, 300)
    fast, slow = lines["fast EMA"].values, lines["slow EMA"].values
    assert fast.shape == slow.shape == (100,)
    # rising prices: the fast average sits above the slow one from the first bar
    assert (fast > slow).all()
    # the same values as computing over all bars and slicing
    full = s.indicators(m)["fast EMA"].values[200:300]
    torch.testing.assert_close(fast, full, rtol=1e-6, atol=1e-9)


# ---- charts ---------------------------------------------------------------------

def test_price_chart_has_candles_lines_and_trade_markers(env):
    rep = replay_run(list_runs(env["settings"])[0], env["settings"])
    f = rep.folds[0]
    v0, v1 = f.fold.validate
    bars = rep.bars[v0:v1]
    fig = charts.price_chart(bars, indicator_lines(f.strategy, rep.market, v0, v1),
                             f.validate_trades)
    kinds = [t.type for t in fig.data]
    assert kinds[0] == "candlestick"
    names = {t.name for t in fig.data}
    assert {"fast EMA", "slow EMA"} <= names
    assert any("entry" in n for n in names) and any("exit" in n for n in names)
    assert len(fig.layout.shapes) == f.validate_trades.height  # one shaded band per trade


def test_landscape_and_fold_charts(env):
    from backtester.optimise.landscape import parameter_grid
    rep = replay_run(list_runs(env["settings"])[0], env["settings"])
    f = rep.folds[0]
    grid = parameter_grid(rep.space, rep.market, {"train": f.fold.train,
                                                  "validate": f.fold.validate},
                          rep.costs, steps=(4, 3))
    fig = charts.landscape_heatmap(grid, "train", f.search_params, 1.0, rep.trials,
                                   title="Train")
    assert [t.type for t in fig.data] == ["heatmap", "scatter", "scatter"]
    assert fig.data[0].z.shape == (3, 4)  # rows: fast ratio, columns: slow period
    bars = charts.fold_sharpe_chart([0, 1], [1.0, 0.5], [-0.2, 0.1], [0.3, 0.0])
    assert [t.name for t in bars.data] == ["Train", "Validate", "Buy and hold (validate)"]


def test_time_gaps_hide_weekends():
    hours = np.arange(0, 24 * 14, 4)
    keep = [h for h in hours if (h // 24) % 7 not in (5, 6)]  # drop days 5 and 6 each week
    x = np.datetime64("2024-01-01", "us") + np.array(keep) * np.timedelta64(1, "h")
    breaks = charts.time_gaps(x)
    assert len(breaks) == 1  # one weekend fully inside the window
    assert breaks[0]["bounds"] == ["2024-01-06T00:00:00.000000", "2024-01-08T00:00:00.000000"]


def test_monthly_returns_compound_within_each_month():
    times = np.array(["2024-01-10", "2024-01-20", "2024-02-05"], dtype="datetime64[us]")
    net = np.array([0.10, 0.10, -0.05])
    df = charts.monthly_returns(times, net)
    jan = df.filter((pl.col("year") == 2024) & (pl.col("month") == 1))["return"][0]
    feb = df.filter((pl.col("year") == 2024) & (pl.col("month") == 2))["return"][0]
    assert jan == pytest.approx(0.21) and feb == pytest.approx(-0.05)
    fig = charts.monthly_heatmap(df)
    assert fig.data[0].type == "heatmap"


def test_equity_and_drawdown_charts(env):
    rep = replay_run(list_runs(env["settings"])[0], env["settings"])
    eq = charts.equity_chart(rep.oos, rep.buy_hold_oos)
    assert [t.name for t in eq.data] == ["Walk-forward", "Buy and hold"]
    dd = charts.drawdown_chart(rep.oos)
    assert max(dd.data[0].y) <= 0.0


def test_metrics_table_formats_columns():
    cols = {"Train": {"sharpe": 1.234, "total_return": 0.1}, "Reserve": None}
    t = charts.metrics_table(cols)
    assert t.columns == ["Metric", "Train", "Reserve"]
    row = t.filter(pl.col("Metric") == "Sharpe").row(0, named=True)
    assert row == {"Metric": "Sharpe", "Train": "1.23", "Reserve": "-"}


# ---- pages ----------------------------------------------------------------------

@pytest.fixture
def app_env(env, monkeypatch):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["toml"]))
    return env


@pytest.mark.parametrize("page", ["trades.py", "performance.py", "metrics.py",
                                  "robustness.py", "compare.py"])
def test_page_renders(app_env, page):
    at = AppTest.from_file(str(APP / "views" / page), default_timeout=60)
    at.session_state["run_id"] = app_env["run_id"]
    at.run()
    assert not at.exception, at.exception
    assert len(at.get("plotly_chart")) + len(at.dataframe) > 0


def test_metrics_page_shows_train_validate_reserve(app_env):
    at = AppTest.from_file(str(APP / "views" / "metrics.py"), default_timeout=60)
    at.session_state["run_id"] = app_env["run_id"]
    at.run()
    cols = at.dataframe[0].value.columns.tolist()
    assert cols[:4] == ["Metric", "Train", "Validate", "Reserve"]


def test_trades_page_switches_timeframe(app_env):
    at = AppTest.from_file(str(APP / "views" / "trades.py"), default_timeout=60)
    at.session_state["run_id"] = app_env["run_id"]
    at.run()
    at.selectbox(key=f"chart_tf_{app_env['run_id']}").set_value("1h").run()
    assert not at.exception, at.exception


def test_main_app_with_no_runs_explains_what_to_do(tmp_path, monkeypatch):
    toml = tmp_path / "settings.toml"
    toml.write_text(f'[data]\nroot = "{tmp_path / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{tmp_path / "data" / "holdout.jsonl"}"\n')
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(toml))
    at = AppTest.from_file(str(APP / "main.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert any("backtester.validate" in m.value for m in [*at.markdown, *at.info])


def test_sharpe_is_finite_in_fixture(env):
    # guard: the fixture's synthetic market must give a usable run
    assert math.isfinite(env["wf"].oos_summary["sharpe"])


# ---- other strategies, end to end ---------------------------------------------

@pytest.fixture(scope="module")
def rules_env(tmp_path_factory):
    """A separate store with a MACD and a Donchian walk-forward logged."""
    from backtester.optimise.search import make_space
    root = tmp_path_factory.mktemp("dash_rules")
    toml = root / "settings.toml"
    toml.write_text(f'[data]\nroot = "{root / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{root / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    store = BarStore(settings.data_root)
    hourly = synthetic_hourly(seed=11)
    store.write(hourly)
    store.write(resample(hourly, Timeframe.H4))
    market = Market.from_bars(load_bars("EURUSD", "4h", settings=settings))
    runs = {}
    for name, space in (("macd", make_space("macd", {"slow_max": "60", "signal_max": "20"})),
                        ("donchian_breakout", make_space("donchian_breakout",
                                                         {"entry_max": "60"}))):
        wf = walk_forward(market, space, CostModel(), train_years=1, validate_years=0.5,
                          n_trials=6, seed=0, min_trades=1, random_runs=3)
        runs[name] = (wf, log_walk_forward(wf, settings=settings, experiment="walk_forward"))
    return {"toml": toml, "settings": settings, "runs": runs}


@pytest.mark.parametrize("name", ["macd", "donchian_breakout"])
def test_replay_reproduces_other_strategies(rules_env, name):
    wf, run_id = rules_env["runs"][name]
    run = next(r for r in list_runs(rules_env["settings"]) if r.run_id == run_id)
    rep = replay_run(run, rules_env["settings"])
    assert rep.warnings == []
    assert rep.space.name == name
    torch.testing.assert_close(rep.oos.net, wf.oos.net)
    assert rep.folds[0].search_params == pytest.approx(wf.folds[0].best_params)


@pytest.mark.parametrize("name", ["macd", "donchian_breakout"])
@pytest.mark.parametrize("page", ["trades.py", "robustness.py", "metrics.py"])
def test_pages_render_other_strategies(rules_env, monkeypatch, name, page):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(rules_env["toml"]))
    at = AppTest.from_file(str(APP / "views" / page), default_timeout=120)
    at.session_state["run_id"] = rules_env["runs"][name][1]
    at.run()
    assert not at.exception, at.exception


def test_macd_price_chart_has_an_indicator_panel(rules_env):
    _, run_id = rules_env["runs"]["macd"]
    run = next(r for r in list_runs(rules_env["settings"]) if r.run_id == run_id)
    rep = replay_run(run, rules_env["settings"])
    f = rep.folds[0]
    v0, v1 = f.fold.validate
    fig = charts.price_chart(rep.bars[v0:v1], indicator_lines(f.strategy, rep.market, v0, v1),
                             f.validate_trades, levels=f.strategy.panel_levels())
    panel = [t for t in fig.data if t.yaxis == "y2"]
    assert {t.name for t in panel} == {"MACD", "signal"}


# ---- pattern strategies ---------------------------------------------------------

PATTERN_SPACES = {"kangaroo_tail": {"zone_days_max": "30", "swing_max": "4"},
                  "trendy_kangaroo": {"zone_days_max": "30", "swing_max": "4",
                                      "trend_period_max": "60"}}


def pattern_bars(timeframe: str, step_hours: int, n=4000, seed=3,
                 start="2019-01-07") -> pl.DataFrame:
    """Bars with realistic wicks and injected patterns, as a store DataFrame.

    The walk is generated per bar, so each timeframe gets its own (patterns would be
    diluted by resampling hourly noise into 4h bars).
    """
    from tests.test_pattern_strategies import pattern_walk
    m = pattern_walk(n=n, seed=seed, inject=0.08)
    ts = np.datetime64(start, "us") + np.arange(n) * np.timedelta64(step_hours, "h")
    half = 0.00005
    mid = lambda t: t.numpy()  # noqa: E731
    df = pl.DataFrame({
        "instrument": "EURUSD", "timeframe": timeframe,
        "timestamp": pl.Series(ts).dt.replace_time_zone("UTC"),
        "bid_open": mid(m.open) - half, "bid_high": mid(m.high) - half,
        "bid_low": mid(m.low) - half, "bid_close": mid(m.close) - half,
        "ask_open": mid(m.open) + half, "ask_high": mid(m.high) + half,
        "ask_low": mid(m.low) + half, "ask_close": mid(m.close) + half,
        "volume": 100.0, "source": "dukascopy",
    })
    return df.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA)


@pytest.fixture(scope="module")
def pattern_env(tmp_path_factory):
    from backtester.optimise.search import make_space
    root = tmp_path_factory.mktemp("dash_patterns")
    toml = root / "settings.toml"
    toml.write_text(f'[data]\nroot = "{root / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{root / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    store = BarStore(settings.data_root)
    store.write(pattern_bars("1h", 1, n=8000, seed=4))
    store.write(pattern_bars("4h", 4))
    market = Market.from_bars(load_bars("EURUSD", "4h", settings=settings))
    runs = {}
    for name, fields in PATTERN_SPACES.items():
        space = make_space(name, {**fields, "bars_per_day": "6"})
        wf = walk_forward(market, space, CostModel(), train_years=1, validate_years=0.5,
                          n_trials=4, seed=0, min_trades=1, random_runs=3)
        runs[name] = (wf, log_walk_forward(wf, settings=settings, experiment="walk_forward",
                                           extra_params={"bars_start": "none",
                                                         "bars_end": "none"}))
    return {"toml": toml, "settings": settings, "runs": runs}


def _pattern_run(pattern_env, name):
    run_id = pattern_env["runs"][name][1]
    return next(r for r in list_runs(pattern_env["settings"]) if r.run_id == run_id)


@pytest.mark.parametrize("name", list(PATTERN_SPACES))
def test_replay_reproduces_pattern_runs(pattern_env, name):
    wf, _ = pattern_env["runs"][name]
    rep = replay_run(_pattern_run(pattern_env, name), pattern_env["settings"])
    assert rep.warnings == []
    assert rep.space.name == name
    assert len(rep.folds) == len(wf.folds)
    for got, want in zip(rep.folds, wf.folds, strict=True):
        assert got.validate_summary["sharpe"] == pytest.approx(want.validate["sharpe"])
    torch.testing.assert_close(rep.oos.net, wf.oos.net)


@pytest.mark.parametrize("name", list(PATTERN_SPACES))
@pytest.mark.parametrize("page", ["trades.py", "performance.py", "metrics.py",
                                  "robustness.py", "compare.py", "reserve.py"])
def test_pattern_pages_render(pattern_env, monkeypatch, name, page):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(pattern_env["toml"]))
    at = AppTest.from_file(str(APP / "views" / page), default_timeout=120)
    at.session_state["run_id"] = pattern_env["runs"][name][1]
    at.run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("name", list(PATTERN_SPACES))
def test_trades_chart_has_zone_and_stop_lines(pattern_env, name):
    rep = replay_run(_pattern_run(pattern_env, name), pattern_env["settings"])
    f = rep.folds[0]
    v0, v1 = f.fold.validate
    fig = charts.price_chart(rep.bars[v0:v1], indicator_lines(f.strategy, rep.market, v0, v1),
                             f.validate_trades)
    assert {"support", "resistance", "stop", "target"} <= {t.name for t in fig.data}
