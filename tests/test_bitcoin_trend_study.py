"""The bitcoin pass mark: each line, luck, and a rising market."""

from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from backtester import bitcoin_trend_study as study
from backtester.bitcoin_trend import TrendRun, run_trend
from backtester.config import HoldoutSettings, Settings

N = 1800


def as_run(rule, hold):
    dates = [date(2013, 1, 1) + timedelta(i) for i in range(len(rule))]
    return TrendRun(dates, np.asarray(rule, float), np.asarray(hold, float),
                    np.ones(len(rule)), 3)


def bars_from(daily):
    """Two bars a day are enough for the rule: 01:00 and 23:00."""
    price = 100 * np.exp(np.cumsum(daily))
    t0 = datetime(2012, 1, 1, tzinfo=UTC)
    n, opens = len(price), np.concatenate([[100], price[:-1]])
    return pl.DataFrame({
        "timestamp": [t0 + timedelta(days=i // 2, hours=1 + 22 * (i % 2)) for i in range(2 * n)],
        "open": np.repeat(opens, 2), "close": np.stack([opens, price], 1).ravel(),
        "volume": np.ones(2 * n)})


def three(daily, eth):
    bars = bars_from(daily)
    return run_trend(bars), run_trend(bars, cost=2 * 0.003), run_trend(bars_from(eth))


# Holding: gains and losses with a deep fall. The good rule skips most of the losses.
HOLD = np.tile(np.r_[np.full(30, .012), np.full(20, -.016)], N // 50)
HOLD = HOLD + np.tile([.004, -.004], N // 2)
GOOD = np.where(HOLD < -.005, 0, HOLD)


def test_all_lines_pass():
    good = as_run(GOOD, HOLD)
    v = study.judge(good, good, good)
    assert v.lines == dict.fromkeys(study.LINES, True) and v.passed


def test_each_line_alone(monkeypatch):
    good, poor = as_run(GOOD, HOLD), as_run(HOLD, GOOD)

    def failed(v):
        assert not v.passed
        return [k for k, ok in v.lines.items() if not ok]

    assert failed(study.judge(good, poor, good)) == ["double_costs"]
    assert failed(study.judge(good, good, poor)) == ["ether"]
    for bad in (slice(0, N // 2), slice(N // 2, N)):   # worse in one half only
        rule = GOOD.copy()
        rule[bad] = HOLD[bad] / 2 - .0003
        assert failed(study.judge(as_run(rule, HOLD), good, good)) == ["halves"]
    # One crash the rule sits through as well
    hold, rule = HOLD.copy(), GOOD.copy()
    hold[N // 2 - 200] = rule[N // 2 - 200] = -.5
    assert failed(study.judge(as_run(rule, hold), good, good)) == ["smaller_fall"]
    monkeypatch.setattr(study, "confidence", lambda *a, **k: 0.5)
    assert failed(study.judge(good, good, good)) == ["beats_holding"]


@pytest.mark.parametrize("value, ok", [(.95, True), (.9499, False), (float("nan"), False)])
def test_confidence_threshold(monkeypatch, value, ok):
    good = as_run(GOOD, HOLD)
    monkeypatch.setattr(study, "confidence", lambda *a, **k: value)
    assert study.judge(good, good, good).lines["beats_holding"] is ok


@pytest.mark.parametrize("value, ok", [(.995, True), (.9949, False)])
def test_stricter_confidence(monkeypatch, value, ok):
    good = as_run(GOOD, HOLD)
    monkeypatch.setattr(study, "confidence", lambda *a, **k: value)
    assert study.judge(good, good, good, .995).lines["beats_holding"] is ok


@pytest.mark.parametrize("rule, ok", [(.4, True), (.401, False)])
def test_fall_threshold(monkeypatch, rule, ok):
    good = as_run(GOOD, HOLD)
    monkeypatch.setattr(study, "worst_fall", lambda r: rule if r is good.rule else .6)
    assert study.judge(good, good, good).lines["smaller_fall"] is ok


def test_worst_fall_by_hand():
    assert study.worst_fall(np.array([.1, -.5, .2, -.5, 1])) == pytest.approx(.7)
    assert study.worst_fall(np.array([-.25, .1])) == pytest.approx(.25)
    assert study.worst_fall(np.array([.1, .1])) == 0


def test_sharpe_by_hand():
    assert study.sharpe(np.array([.01, .03])) == pytest.approx(.02 / .01 * np.sqrt(365))
    assert np.isnan(study.sharpe(np.zeros(5)))


def test_confidence_matches_plain_resampling():
    rng = np.random.default_rng(4)
    hold = rng.normal(.001, .03, 1000)
    rule = np.where(rng.random(1000) < .6, hold, 0)
    got = study.confidence(rule, hold)
    assert got == study.confidence(rule, hold)
    wins = 0
    for _ in range(3000):
        starts = rng.integers(0, 1000, 12)
        idx = ((starts[:, None] + np.arange(90)) % 1000).ravel()[:1000]
        wins += study.sharpe(rule[idx]) > study.sharpe(hold[idx])
    assert got == pytest.approx(wins / 3000, abs=.03)


def test_same_days_resampled():
    x = np.random.default_rng(5).normal(.001, .03, 1000)
    assert study.confidence(x, x) == 0           # never better than itself
    assert study.confidence(x + 1e-5, x) == 1    # always better by a hair


def test_never_trading_fails():
    flat = as_run(np.zeros(N), HOLD)
    v = study.judge(flat, flat, flat)
    assert not v.lines["beats_holding"] and not v.lines["halves"]
    assert not v.lines["double_costs"] and not v.lines["ether"]


def test_random_and_rising_markets_rarely_pass():
    rng, first, full = np.random.default_rng(6), 0, 0
    for i in range(300):
        drift = [0, .001, .002][i % 3]
        runs = three(rng.normal(drift, .035, 2700), rng.normal(drift, .045, 1500))
        v = study.judge(*runs)
        first += v.lines["beats_holding"]
        full += v.passed
    print("beats_holding", first / 300, "full", full / 300)
    assert first / 300 <= .08
    assert full < first or full == 0


def test_planted_trend_passes():
    rng = np.random.default_rng(7)

    def cycles(n):
        return np.where(np.arange(n) % 1000 < 600, .006, -.006) + rng.normal(0, .03, n)

    v = study.judge(*three(cycles(4700), cycles(2900)))
    assert v.passed, v


def test_logged_apart(tmp_path, monkeypatch):
    import mlflow

    from backtester.tracking.mlflow_log import tracking_uri
    root = tmp_path / "data"
    settings = Settings(root, HoldoutSettings(datetime(2025, 7, 1, tzinfo=UTC), root / "log"))
    good = as_run(GOOD, HOLD)
    run_id = study.log_study(study.judge(good, good, good), good, settings)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).name.endswith(study.EXPERIMENT)
    assert run.data.params["passed"] == "True"
    assert [a.path for a in client.list_artifacts(run_id)] == ["daily_returns.csv"]


def test_main(monkeypatch, capsys):
    rng, seen, starts = np.random.default_rng(8), [], []

    def load(market, settings):
        seen.append(market)
        n = {"BTCUSD": 4900, "ETHUSD": 1500}[market]
        return bars_from(rng.normal(.001, .03, n))

    def spy(bars, start=None, **kw):
        starts.append((start, kw))
        return run_trend(bars, start=start, **kw)

    monkeypatch.setattr(study, "load_crypto", load)
    monkeypatch.setattr(study, "run_trend", spy)
    monkeypatch.setattr(study, "load_settings", lambda: SimpleNamespace())
    monkeypatch.setattr(study, "log_study", lambda *a: pytest.fail("logged"))
    assert study.main(["--no-track"]) == 0
    assert seen == ["BTCUSD", "ETHUSD"]
    assert starts[:3] == [(date(2013, 1, 1), {}), (date(2013, 1, 1), {"cost": .006}), (None, {})]
    assert [kw["days"] for _, kw in starts[3:]] == [100, 150, 250, 300]
    out = capsys.readouterr().out
    assert "FAIL" in out or "PASS" in out
    with pytest.raises(SystemExit):
        study.main(["--help"])
    assert [w for w in capsys.readouterr().out.split() if w.startswith("--")] == [
        "--help", "--no-track"]


def test_main_judges_and_logs_the_right_runs(monkeypatch):
    runs = {}

    def fake_run(bars, start=None, days=200, cost=.003):
        return runs.setdefault((bars, start, days, cost), as_run(GOOD, HOLD))

    monkeypatch.setattr(study, "load_settings", lambda: "settings")
    monkeypatch.setattr(study, "load_crypto", lambda market, settings: market)
    monkeypatch.setattr(study, "run_trend", fake_run)
    judged, logged, judge = [], [], study.judge
    monkeypatch.setattr(study, "judge", lambda *a: judged.append(a) or judge(*a))
    monkeypatch.setattr(study, "log_study", lambda *a: logged.append(a))
    study.main([])
    btc, start = runs["BTCUSD", study.START, 200, .003], study.START
    want = btc, runs["BTCUSD", start, 200, .006], runs["ETHUSD", None, 200, .003]
    assert len(judged) == 1 and all(a is b for a, b in zip(judged[0], want, strict=True))
    assert logged[0][1] is btc and logged[0][2] == "settings"


def test_blocks_keep_neighbouring_days_together():
    # Long good and bad spells make the outcome less certain than shuffled days would.
    rng = np.random.default_rng(9)
    hold = rng.normal(0, .03, 1800)
    edge = np.where(np.arange(1800) % 600 < 330, .004, -.004)
    rule = hold + edge
    shuffled = rng.permutation(1800)
    assert study.confidence(rule, hold) < study.confidence(rule[shuffled], hold[shuffled]) - .05


def test_constants():
    assert (study.START, study.RESAMPLES, study.BLOCK) == (date(2013, 1, 1), 10_000, 90)
    assert (study.MIN_CONFIDENCE, study.MAX_FALL_RATIO) == (.95, 2 / 3)
