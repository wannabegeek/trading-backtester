"""The time-of-day study: pooling, pass mark, relative volume, logging."""

import math
from dataclasses import replace

import mlflow
import numpy as np
import polars as pl
import pytest
import torch

from backtester import sessions_study as study
from backtester.engine import BacktestResult, Market
from backtester.metrics.deflated import expected_max_sharpe
from backtester.strategies.sessions import PAIRS, RULES, _closed, usd_exposure
from backtester.tracking.mlflow_log import tracking_uri
from backtester.tracking.runs import list_runs

H = np.timedelta64(1, "h")


def fake_market(pair, edge_bps=0.0, seed=0, start="2016-01-01", stop="2024-01-01", noise=5.0):
    """Hourly bars with ``edge_bps`` an hour in the direction of the European fix rule."""
    ts = np.arange(np.datetime64(start, "us"), np.datetime64(stop, "us"), H)
    ts = ts[~_closed(ts)]
    rng = np.random.default_rng([seed, PAIRS.index(pair)])
    sign = 1 if pair.startswith("USD") else -1
    drift = edge_bps * sign * usd_exposure(ts, RULES["europe_fix"][pair])
    step = (rng.normal(0, noise, ts.size) + drift) / 1e4  # move during the hour
    opens = torch.tensor(np.exp(np.concatenate([[0.0], np.cumsum(step)[:-1]])))
    return Market(pair, "1h", ts, opens, opens, opens, opens, opens * 0.5e-4)


def fake_markets(edge_bps, seed=0):
    return {p: fake_market(p, edge_bps, seed) for p in PAIRS}


def drop(m, start, stop):
    """``m`` without the bars in [start, stop)."""
    keep = (m.timestamps < np.datetime64(start)) | (m.timestamps >= np.datetime64(stop))
    k = torch.tensor(keep)
    return replace(m, timestamps=m.timestamps[keep], open=m.open[k], high=m.high[k],
                   low=m.low[k], close=m.close[k], spread_open=m.spread_open[k])


def test_planted_effect_passes():
    v = study.judge("europe_fix", fake_markets(2.0))
    assert v.lines == dict.fromkeys(study.LINES, True)
    assert v.passed and v.shifts_beaten >= 18
    assert v.gross_sharpe > v.sharpe


def test_no_effect_fails_without_running_shifts(monkeypatch):
    shifts = []
    real = study.run_rule

    def spy(rule, markets, shift=0):
        shifts.append(shift)
        return real(rule, markets, shift)

    monkeypatch.setattr(study, "run_rule", spy)
    v = study.judge("europe_fix", fake_markets(0.0))
    assert not v.passed
    assert v.lines["shifts"] is None and v.shifts_beaten is None
    assert set(shifts) == {0}


# ---- each pass-mark line on its own, with exact Sharpes ---------------------

T = np.datetime64("2010-01-01", "us") + np.arange(15 * 365 * 24) * H
PPY = 365.25 * 24


def exact(sharpe, times=T, seed=0):
    """Returns whose annualised Sharpe is ``sharpe`` over every tenth of the period."""
    x = np.random.default_rng(seed).normal(size=(10, times.size // 10))
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    return (x.ravel() + sharpe / math.sqrt(PPY)) * 1e-4


def fake_run(pair, net, gross=None):
    t = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    gross = net if gross is None else gross
    z = torch.zeros(net.size, dtype=torch.float64)
    return study.PairRun(pair, BacktestResult(z, t(gross), z, z, t(net), T, z + 1, PPY), 0, 0)


def judge_stub(monkeypatch, net, gross=None, shift_gross=None, shift_net=None,
               rule="europe_fix", extra=None):
    """Judge seven pairs that all earn ``net``, plus a per-pair ``extra`` that pools to zero."""
    def fake(rule, markets, shift=0):
        if shift:
            g = exact((shift_gross or (lambda k: -1.0))(shift))
            n = g if shift_net is None else exact(shift_net)
            return [fake_run(p, n, g) for p in PAIRS]
        extras = [0.0] * 7 if extra is None else extra
        return [fake_run(p, net + e, gross) for p, e in zip(PAIRS, extras, strict=True)]
    monkeypatch.setattr(study, "run_rule", fake)
    return study.judge(rule, {})


def failing(v):
    return [k for k, ok in v.lines.items() if ok is False]


def test_line_sharpe_and_deflated(monkeypatch):
    v = judge_stub(monkeypatch, exact(0.45))
    assert failing(v) == ["sharpe", "deflated"] and v.sharpe == pytest.approx(0.45, abs=0.01)
    v = judge_stub(monkeypatch, exact(0.58))
    assert failing(v) == ["deflated"] and not v.passed
    v = judge_stub(monkeypatch, exact(0.70))
    assert failing(v) == [] and v.passed


def test_costs_count(monkeypatch):
    v = judge_stub(monkeypatch, exact(0.2), gross=exact(2.0))
    assert failing(v) == ["sharpe", "deflated"]
    assert v.gross_sharpe == pytest.approx(2.0, abs=0.01)


def test_line_pairs(monkeypatch):
    big = 1e-5  # far larger than the mean return, and cancels in the pool
    three = [big / 3] * 3 + [-big / 4] * 4
    four = [big / 4] * 4 + [-big / 3] * 3
    assert failing(judge_stub(monkeypatch, exact(1.0), extra=three)) == ["pairs"]
    assert failing(judge_stub(monkeypatch, exact(1.0), extra=four)) == []


@pytest.mark.parametrize("good_first", [True, False])
def test_line_halves(monkeypatch, good_first):
    good, bad = exact(3.0), exact(-0.3)
    half = T.size // 2
    net = np.concatenate([good[:half], bad[half:]] if good_first else [bad[:half], good[half:]])
    v = judge_stub(monkeypatch, net, rule="home_hours")
    assert failing(v) == ["halves"]


def test_line_since_2020(monkeypatch):
    # a losing stretch from 2020 on, inside a second half that is still positive
    net = np.where(T < np.datetime64("2020-01-01"), exact(3.0), exact(-0.3))
    v = judge_stub(monkeypatch, net)
    assert failing(v) == ["since_2020"]
    assert judge_stub(monkeypatch, net, rule="home_hours").passed


@pytest.mark.parametrize("worse, ok", [(17, False), (18, True)])
def test_line_shifts(monkeypatch, worse, ok):
    v = judge_stub(monkeypatch, exact(1.0), shift_gross=lambda k: 0.5 if k <= worse else 1.5)
    assert v.shifts_beaten == worse and v.lines["shifts"] is ok and v.passed is ok


def test_shifts_compared_before_costs(monkeypatch):
    v = judge_stub(monkeypatch, exact(1.0), gross=exact(1.2), shift_gross=lambda k: 1.5,
                   shift_net=-3.0)
    assert v.shifts_beaten == 0


def test_since_2020_not_applied_to_home_hours():
    v = study.judge("home_hours", fake_markets(0.0))
    assert v.lines["since_2020"] is None


def test_effect_that_ends_in_2020_fails():
    markets = {}
    for p in PAIRS:
        a, b = fake_market(p, 3.0, stop="2020-01-01"), fake_market(p, -0.5, start="2020-01-01")
        scale = a.open[-1]
        cat = lambda f, a=a, b=b, s=scale: torch.cat([getattr(a, f), getattr(b, f) * s])  # noqa: E731
        markets[p] = Market(p, "1h", np.concatenate([a.timestamps, b.timestamps]),
                            cat("open"), cat("high"), cat("low"), cat("close"),
                            cat("spread_open"))
    v = study.judge("europe_fix", markets)
    assert v.lines["sharpe"] and not v.lines["since_2020"] and not v.passed


def test_luck_threshold():
    assert expected_max_sharpe(3, 1 / 15.5) == pytest.approx(0.217, abs=0.002)


def test_pool_missing_bars():
    markets = {p: fake_market(p, start="2023-01-01", stop="2023-02-01") for p in PAIRS}
    # GBPUSD lacks the bar that opens at 10:00 on a weekday, inside the short window
    markets["GBPUSD"] = drop(markets["GBPUSD"], "2023-01-11T10:00", "2023-01-11T11:00")
    runs = study.run_rule("europe_fix", markets)[:2]
    at = pl.col("entry_time") == np.datetime64("2023-01-11T10:00", "us")
    eur = runs[0].result
    i = int(np.flatnonzero(eur.entry_times == np.datetime64("2023-01-11T10:00"))[0])
    assert study.pool(runs).filter(at)["net"].item() == pytest.approx(float(eur.net[i]) / 2)


def test_carried_counts():
    m = {p: fake_market(p, start="2023-01-01", stop="2023-02-01") for p in PAIRS}
    for rule in RULES:
        assert all((r.carried_gap, r.carried_rollover) == (0, 0) for r in study.run_rule(rule, m))
    inside = {**m, "EURUSD": drop(m["EURUSD"], "2023-01-11T08:00", "2023-01-11T11:00")}
    r = study.run_rule("europe_fix", inside)[0]
    assert (r.carried_gap, r.carried_rollover) == (1, 0)
    # last bar 09:00 UTC, next one the following day: held through 17:00 New York (22:00 UTC)
    across = {**m, "EURUSD": drop(m["EURUSD"], "2023-01-11T10:00", "2023-01-12T00:00")}
    r = study.run_rule("europe_fix", across)[0]
    assert (r.carried_gap, r.carried_rollover) == (1, 1)


def test_missing_pair():
    with pytest.raises(ValueError, match="NZDUSD"):
        study.run_rule("europe_fix", {p: fake_market(p, stop="2016-02-01")
                                      for p in PAIRS if p != "NZDUSD"})


def bars(volume, start="2023-01-01"):
    ts = np.datetime64(start, "us") + np.arange(len(volume)) * H
    return pl.DataFrame({"timestamp": ts, "volume": volume}).with_columns(
        pl.col("timestamp").dt.replace_time_zone("UTC"))


def test_relative_volume():
    v = np.full(24 * 30, 100.0)
    v[24 * 25] = 200.0
    rel = study.relative_volume(bars(v))["rel"].to_list()
    assert rel[:24 * 20] == [None] * (24 * 20)
    assert rel[24 * 20] == 1.0
    assert rel[24 * 25] == 2.0          # not diluted by itself
    assert rel[24 * 26] == pytest.approx(100 / 105)


def test_volume_split_uses_bar_before_entry():
    m = {p: fake_market(p, start="2023-01-01", stop="2023-04-01") for p in PAIRS}
    runs = study.run_rule("europe_fix", m)
    out = {}
    for r in runs:
        ts = m[r.instrument].timestamps
        entries = study.trade_log(r.result)["entry_time"].to_numpy()
        ramp = np.linspace(100, 200, ts.size)  # rising volume: always above its past average
        falling = np.where(np.isin(ts + H, entries), ramp, ramp[::-1])
        out[r.instrument] = pl.DataFrame({"timestamp": ts, "volume": falling}).with_columns(
            pl.col("timestamp").dt.replace_time_zone("UTC"))
    split = study.volume_split(runs, out)
    assert split["busy_trades"] > 0 and split["quiet_trades"] == 0
    assert math.isfinite(split["busy_bps"])


def test_log_study(settings):
    markets = fake_markets(0.0)
    v = study.judge("europe_fix", markets)
    run_id = study.log_study(v, study.run_rule("europe_fix", markets), settings)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.get_run(run_id)
    assert run.data.params["rule"] == "europe_fix"
    assert run.data.metrics["sharpe"] == pytest.approx(v.sharpe)
    assert "sharpe_EURUSD" in run.data.metrics
    assert [a.path for a in client.list_artifacts(run_id)] == ["pooled_returns.csv"]
    assert client.get_experiment(run.info.experiment_id).name == "sessions_study"
    assert list_runs(settings) == []


def test_main_respects_reserve(monkeypatch, capsys):
    calls = []

    def fake_load(instrument, timeframe, **kw):
        calls.append((instrument, timeframe, kw))
        m = fake_market(instrument, stop="2021-06-01")
        o, half = m.open.numpy(), m.spread_open.numpy() / 2
        return pl.DataFrame({
            "instrument": instrument, "timeframe": "1h", "timestamp": m.timestamps,
            "open": o, "high": o, "low": o, "close": o, "ask_open": o + half,
            "bid_open": o - half, "volume": np.ones(o.size),
        }).with_columns(pl.col("timestamp").dt.replace_time_zone("UTC"))

    monkeypatch.setattr(study, "load_bars", fake_load)
    assert study.main(["--no-track"]) == 0
    assert [c[0] for c in calls] == list(PAIRS)
    assert not any(kw.get("holdout") for _, _, kw in calls)
    out = capsys.readouterr().out
    assert all(rule in out for rule in RULES)
