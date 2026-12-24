import math
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from backtester import pooled as pooled_cli
from backtester.config import load_settings
from backtester.dashboard import charts, pooled
from backtester.dashboard.compare import luck_threshold
from backtester.metrics.deflated import probabilistic_sharpe, return_moments
from backtester.tracking.mlflow_log import _experiment_id, tracking_uri
from backtester.tracking.runs import list_runs

APP = Path(__file__).resolve().parent.parent / "app"
T0 = np.datetime64("2020-01-06T00:00:00", "us")


def log_run(settings, instrument, net, first_bar=0, *, strategy="kangaroo_tail",
            timeframe="4h", sharpe=1.0, trades=10, percentiles=(0.5,), extra=None,
            start_time=None):
    """Log a walk-forward run directly, with exactly the returns given (4-hourly bars)."""
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    exp_id = _experiment_id(client, "walk_forward", settings)
    run = client.create_run(exp_id, start_time=start_time)
    rid = run.info.run_id
    params = {"instrument": instrument, "timeframe": timeframe, "strategy": strategy,
              "train_years": "1", "validate_years": "1", "space_use_density": "True",
              **(extra or {})}
    for k, v in params.items():
        client.log_param(rid, k, v)
    client.log_metric(rid, "oos_sharpe", sharpe)
    client.log_metric(rid, "oos_trades", trades)
    client.log_metric(rid, "n_folds", len(percentiles))
    with tempfile.TemporaryDirectory() as tmp:
        times = T0 + (first_bar + np.arange(len(net))) * np.timedelta64(4, "h")
        pl.DataFrame({"entry_time": times, "position": np.ones(len(net)),
                      "net_return": np.asarray(net, dtype=float)}
                     ).write_csv(Path(tmp) / "oos_returns.csv")
        pl.DataFrame({"fold": range(len(percentiles)),
                      "strategy_percentile": list(percentiles)}
                     ).write_csv(Path(tmp) / "folds.csv")
        client.log_artifact(rid, str(Path(tmp) / "oos_returns.csv"))
        client.log_artifact(rid, str(Path(tmp) / "folds.csv"))
    client.set_terminated(rid)
    return rid


@pytest.fixture
def env(tmp_path):
    toml = tmp_path / "settings.toml"
    toml.write_text(f'[data]\nroot = "{tmp_path / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{tmp_path / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    # an older EURUSD run (must be ignored), the latest EURUSD, and GBPUSD one bar later
    log_run(settings, "EURUSD", [0.5] * 4, sharpe=-1.0, trades=99, start_time=1_000)
    log_run(settings, "EURUSD", [0.01, 0.02, 0.0, -0.01], sharpe=1.0, trades=10,
            percentiles=(0.6, 0.8), start_time=2_000_000)
    log_run(settings, "GBPUSD", [0.02, 0.0, 0.01, 0.03], first_bar=1, sharpe=0.5, trades=7,
            percentiles=(0.5,), start_time=3_000_000)
    return {"toml": toml, "settings": settings, "runs": list_runs(settings)}


def key_of(runs):
    return pooled.pool_key(runs[0])


def test_latest_run_per_pair_is_used(env):
    latest = pooled.latest_per_pair(env["runs"])
    assert list(latest) == [key_of(env["runs"])]
    runs = latest[key_of(env["runs"])]
    assert sorted(r.instrument for r in runs) == ["EURUSD", "GBPUSD"]
    assert {r.metrics["oos_trades"] for r in runs} == {10.0, 7.0}  # not the old run's 99


def test_pooled_net_is_equal_weight_with_missing_as_zero(env):
    runs = pooled.latest_per_pair(env["runs"])[key_of(env["runs"])]
    df = pooled.pooled_returns(runs)
    assert df.columns[0] == "entry_time"
    assert {"net_EURUSD", "net_GBPUSD", "net"} <= set(df.columns)
    assert df["entry_time"].is_sorted()
    assert df["net_EURUSD"].to_list() == [0.01, 0.02, 0.0, -0.01, 0.0]
    assert df["net_GBPUSD"].to_list() == [0.0, 0.02, 0.0, 0.01, 0.03]
    np.testing.assert_allclose(df["net"].to_numpy(), [0.005, 0.02, 0.0, 0.0, 0.015])


def test_summary_counts_and_candidate_rule(env):
    runs = pooled.latest_per_pair(env["runs"])[key_of(env["runs"])]
    s = pooled.pooled_summary(runs, env["runs"])
    assert (s["pairs"], s["trades"], s["positive_pairs"]) == (2, 17, 2)
    assert s["beats_random"] == pytest.approx(np.mean([0.7, 0.5]))
    net = np.array([0.005, 0.02, 0.0, 0.0, 0.015])
    m = return_moments(net)
    ppy = 4 / (16 / 24 / 365.25)  # five 4-hourly bars span 16 hours
    assert s["sharpe"] == pytest.approx(m["sharpe"] * math.sqrt(ppy))
    assert s["psr"] == pytest.approx(
        probabilistic_sharpe(m["sharpe"], 0.0, 5, m["skew"], m["kurtosis"]))
    bench = luck_threshold(env["runs"]) / math.sqrt(ppy)
    assert s["deflated"] == pytest.approx(
        probabilistic_sharpe(m["sharpe"], bench, 5, m["skew"], m["kurtosis"]))
    assert s["candidate"] is False  # both pairs positive, but only 2 of the 7 majors


def test_candidate_needs_deflated_and_most_pairs_positive(tmp_path):
    toml = tmp_path / "settings.toml"
    toml.write_text(f'[data]\nroot = "{tmp_path / "data"}"\n\n[holdout]\n'
                    f'cutoff = "2024-07-01T00:00:00Z"\n'
                    f'access_log = "{tmp_path / "data" / "holdout.jsonl"}"\n')
    settings = load_settings(toml)
    strong = 0.001 + 0.0004 * np.sin(np.arange(400))
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"]
    for i, pair in enumerate(pairs):
        log_run(settings, pair, strong, sharpe=-0.1 if pair == "USDCAD" else 2.0,
                start_time=1_000 * (i + 1))
    runs = list_runs(settings)
    assert pooled.UNIVERSE == 7
    s = pooled.pooled_summary(runs[:], runs)
    assert s["deflated"] >= 0.95 and s["positive_pairs"] == 4 and s["candidate"] is True
    # three of four run pairs positive is most pairs run, but not most of the 7 majors
    runs2 = [r for r in runs if r.instrument != "GBPUSD"]
    s2 = pooled.pooled_summary(runs2, runs)
    assert s2["deflated"] >= 0.95
    assert s2["pairs"] == 4 and s2["positive_pairs"] == 3 and s2["candidate"] is False
    # four positive of seven but not most of the pairs run is not a candidate either
    for pair in ("NZDUSD", "USDCHF"):
        log_run(settings, pair, strong, sharpe=-0.1, start_time=9_000)
    runs3 = list_runs(settings)
    log_run(settings, "EURGBP", strong, sharpe=-0.1, start_time=9_500)
    runs4 = list_runs(settings)
    s3 = pooled.pooled_summary(runs3, runs3)
    assert (s3["pairs"], s3["positive_pairs"]) == (7, 4) and s3["deflated"] >= 0.95
    assert s3["candidate"] is True
    s4 = pooled.pooled_summary(runs4, runs4)
    assert (s4["pairs"], s4["positive_pairs"], s4["candidate"]) == (8, 4, False)


def test_pairs_shown_out_of_the_universe(env, monkeypatch, capsys):
    table = pooled.pooled_table(env["runs"])
    assert table["Pairs"].to_list() == ["2 of 7"]
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["toml"]))
    assert pooled_cli.main([]) == 0
    assert "2 of 7" in capsys.readouterr().out


def test_controls_pool_separately(env):
    log_run(env["settings"], "EURUSD", [0.01, 0.0, 0.01, 0.0], sharpe=0.2,
            extra={"space_use_density": "False"}, start_time=4_000_000)
    runs = list_runs(env["settings"])
    latest = pooled.latest_per_pair(runs)
    assert len(latest) == 2
    # the default (density on) is not shown; switching it off is
    control = next(k for k in latest if "no density" in k[3])
    assert "density" not in key_of(env["runs"])[3]
    assert [r.instrument for r in latest[control]] == ["EURUSD"]
    table = pooled.pooled_table(runs)
    assert table.height == 2


def test_pair_table_has_one_row_per_pair(env):
    runs = pooled.latest_per_pair(env["runs"])[key_of(env["runs"])]
    t = pooled.pair_table(runs)
    assert sorted(t["Instrument"].to_list()) == ["EURUSD", "GBPUSD"]
    assert t.filter(pl.col("Instrument") == "EURUSD")["Trades"][0] == 10


def test_pooled_page_renders(env, monkeypatch):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["toml"]))
    at = AppTest.from_file(str(APP / "views" / "pooled.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.dataframe) == 1
    assert "Reserve candidate" in at.dataframe[0].value.columns


def test_cli_prints_table(env, monkeypatch, capsys):
    monkeypatch.setenv("BACKTESTER_SETTINGS", str(env["toml"]))
    assert pooled_cli.main([]) == 0
    out = capsys.readouterr().out
    assert "kangaroo_tail" in out and "Deflated" in out
    assert pooled_cli.main(["--strategy", "kangaroo_tail", "--timeframe", "4h"]) == 0
    out = capsys.readouterr().out
    assert "EURUSD" in out and "GBPUSD" in out


def test_run_without_returns_counts_as_a_pair_that_never_traded(env):
    rid = log_run(env["settings"], "USDJPY", [0.0] * 4, sharpe=0.1, trades=3,
                  start_time=5_000_000)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(env["settings"]))
    # a run logged without the artifact: same params, nothing attached
    bare = client.create_run(client.get_run(rid).info.experiment_id, start_time=6_000_000)
    for k, v in client.get_run(rid).data.params.items():
        client.log_param(bare.info.run_id, k, "AUDUSD" if k == "instrument" else v)
    client.log_metric(bare.info.run_id, "oos_sharpe", 0.1)
    client.log_metric(bare.info.run_id, "oos_trades", 4)
    runs = list_runs(env["settings"])
    pool = [r for r in pooled.latest_per_pair(runs)[key_of(env["runs"])]
            if r.instrument in ("EURUSD", "GBPUSD", "AUDUSD")]
    assert len(pool) == 3
    df = pooled.pooled_returns(pool)
    assert df["net_AUDUSD"].to_list() == [0.0] * 5
    np.testing.assert_allclose(df["net"].to_numpy(),
                               np.array([0.005, 0.02, 0.0, 0.0, 0.015]) * 2 / 3)
    s = pooled.pooled_summary(pool, runs)
    assert (s["pairs"], s["trades"]) == (3, 21)


def test_pooled_equity_chart_draws_the_compounded_net(env):
    runs = pooled.latest_per_pair(env["runs"])[key_of(env["runs"])]
    df = pooled.pooled_returns(runs)
    fig = charts.equity_chart(pooled.pooled_result(df), None, title="t", name="Pooled")
    assert len(fig.data) == 1
    assert fig.data[0].y[-1] == pytest.approx(np.prod(1 + df["net"].to_numpy()))


# ---- set-ups tell runs apart (F1) ----------------------------------------------------

def _run_with_space(base, overrides, run_id, strategy="trendy_kangaroo"):
    from dataclasses import replace

    from backtester.optimise.search import make_space
    space = make_space(strategy, {"bars_per_day": "6", **overrides}).describe()
    params = {**{k: v for k, v in base.params.items() if not k.startswith("space_")},
              "strategy": strategy, **{f"space_{k}": str(v) for k, v in space.items()}}
    return replace(base, run_id=run_id, params=params)


TRENDY_VARIANTS = [{}, {"trend": "htf_ema"}, {"max_hold": "5"}, {"size_mult": "2.5"}]


def test_trendy_variants_have_distinct_setups_and_pool_keys(env):
    from dataclasses import replace

    from backtester.dashboard.compare import _setup
    base = env["runs"][0]
    runs = [_run_with_space(base, o, str(i)) for i, o in enumerate(TRENDY_VARIANTS)]
    setups = [_setup(r.params) for r in runs]
    assert len(set(setups)) == 4
    assert len({pooled.pool_key(r) for r in runs}) == 4
    default, htf, hold, size = setups
    assert "trend ema" not in default and "max hold" not in default and "size mult" not in default
    assert "trend htf_ema" in htf and "trend period 10-50" in htf
    assert "max hold 5" in hold and "size mult 2.5" in size
    assert "trend period 20-200" in default and "bars per day" not in default
    # one pooled row per set-up, not one mixed row
    two = [_run_with_space(base, o, f"{i}b") for i, o in enumerate(TRENDY_VARIANTS[:2])]
    two = [replace(r, params={**r.params, "instrument": "USDJPY"}) for r in two]
    latest = pooled.latest_per_pair(runs + two)
    assert len(latest) == 4
    assert sorted(len(v) for v in latest.values()) == [1, 1, 2, 2]


def test_setup_names_switched_off_controls_and_drops_unsearched_ranges(env):
    from backtester.dashboard.compare import _setup
    base = env["runs"][0]
    r = _run_with_space(base, {"use_density": "false", "use_zones": "false"}, "x",
                        strategy="kangaroo_tail")
    text = _setup(r.params)
    assert "no density" in text and "no zones" in text
    assert "bandwidth" not in text and "confidence" not in text
    assert "zone days 20-250" in text and "long/short" in text
    on = _setup(_run_with_space(base, {}, "y", strategy="kangaroo_tail").params)
    assert "bandwidth 0.1-1" in on and "zones" not in on and "density" not in on


def test_pool_key_uses_every_fixed_param_not_just_the_display(env):
    from backtester.dashboard.compare import _setup
    base = env["runs"][0]
    a = _run_with_space(base, {"buffer": "0.2"}, "a", strategy="kangaroo_tail")
    b = _run_with_space(base, {"buffer": "0.2000001"}, "b", strategy="kangaroo_tail")
    assert _setup(a.params) == _setup(b.params)  # both read "buffer 0.2"
    assert pooled.pool_key(a) != pooled.pool_key(b)
    # bars_per_day is the timeframe's business, not the set-up's
    c = _run_with_space(base, {"buffer": "0.2", "bars_per_day": "24"}, "c",
                        strategy="kangaroo_tail")
    assert pooled.pool_key(a) == pooled.pool_key(c)
