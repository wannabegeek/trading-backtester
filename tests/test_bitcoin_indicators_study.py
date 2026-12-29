"""The ten tries: which run feeds which line, luck, and a planted effect."""

import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from backtester import bitcoin_indicators as bi
from backtester import bitcoin_indicators_study as study
from backtester.bitcoin_trend import TrendRun
from backtester.config import HoldoutSettings, Settings


def run_of(tag):
    n = 1000
    r = np.random.default_rng(tag).normal(.001, .03, (2, n))
    return TrendRun([date(2018, 7, 1) + timedelta(i) for i in range(n)], r[0], r[1],
                    np.ones(n), 3)


def hourly(drift, vol, rng, start):
    """Hourly bars with random moves around each day's drift.

    Spreading a day's move evenly over its hours would hand 4-hour bars a real trend.
    """
    n = len(drift) * 24
    close = 100 * np.exp(np.cumsum(np.repeat(drift / 24, 24) + rng.normal(0, vol / 24**.5, n)))
    o = np.r_[100, close[:-1]]
    t0 = datetime(*start, tzinfo=UTC)
    return pl.DataFrame({
        "timestamp": pl.datetime_range(t0, t0 + timedelta(hours=n - 1), "1h", eager=True,
                                       time_unit="us"),
        "open": o, "high": np.maximum(o, close), "low": np.minimum(o, close), "close": close,
        "volume": np.ones(n)})


DAYS = {"BTCUSD": ((2012, 1, 1), 4930), "ETHUSD": ((2017, 8, 17), 2875)}


def use_prices(monkeypatch, tmp_path, drift, vol, rng, seeds=1, trials=8):
    monkeypatch.setattr(study, "load_crypto", lambda k, s: hourly(
        drift(np.arange(DAYS[k][1])), vol, rng, DAYS[k][0]))
    monkeypatch.setattr(study, "SEEDS", seeds)
    monkeypatch.setattr(study, "TRIALS", trials)
    monkeypatch.setattr(study, "WORKERS", 1)
    monkeypatch.setattr(study, "load_settings", lambda: SimpleNamespace(data_root=tmp_path))


@pytest.fixture
def verdicts(monkeypatch):
    seen, judge = [], study.judge
    monkeypatch.setattr(study, "judge", lambda *a: seen.append(judge(*a)) or seen[-1])
    return seen


def settings_of(timeframe, strategy):
    return {(0, 2017): {"x": bi.STRATEGIES.index(strategy) + 10 * bi.TIMEFRAMES.index(timeframe)}}


def test_main_judges_right_runs(monkeypatch, tmp_path):
    tuned, runs, judged, logged = [], {}, [], []

    def replay(market, strategy, chosen, years=bi.YEARS, cost=.003):
        assert chosen == settings_of(market[1], strategy)    # its own
        key = market, strategy, tuple(years), cost
        return runs.setdefault(key, (run_of(len(runs)), [run_of(99)]))

    def tune(market, strategy, **kw):
        tuned.append((market, strategy, kw))
        return settings_of(market[1], strategy)

    monkeypatch.setattr(study, "load_settings", lambda: SimpleNamespace(data_root=tmp_path))
    monkeypatch.setattr(study, "load_crypto", lambda k, s: k)
    monkeypatch.setattr(study, "crypto_market", lambda bars, name, tf: (bars, tf))
    monkeypatch.setattr(study, "tune", tune)
    monkeypatch.setattr(study, "replay", replay)
    judge = study.judge
    monkeypatch.setattr(study, "judge", lambda *a: judged.append(a) or judge(*a))
    monkeypatch.setattr(study, "log_try", lambda *a: logged.append(a))
    assert study.main([]) == 0

    tries = [(s, tf) for tf in ("1d", "4h") for s in bi.STRATEGIES]
    assert [(s, m[1]) for m, s, _ in tuned] == tries
    assert {m[0] for m, _, _ in tuned} == {"BTCUSD"}    # ether is never tuned
    assert all(kw == {"seeds": 20, "trials": 100, "workers": 8} for _, _, kw in tuned)
    assert len(judged) == len(logged) == 10
    for (s, tf), got, log in zip(tries, judged, logged, strict=True):
        eth_years = tuple(range({"1d": 2020, "4h": 2018}[tf], 2025))
        want = [runs[k][0] for k in ((("BTCUSD", tf), s, bi.YEARS, .003),
                                     (("BTCUSD", tf), s, bi.YEARS, .006),
                                     (("ETHUSD", tf), s, eth_years, .003))]
        assert all(a is b for a, b in zip(got[:3], want, strict=True)) and got[3] == .995
        assert log[0].strategy == s and log[0].timeframe == tf and log[0].btc is want[0]


def test_whole_study_on_rising_market(monkeypatch, tmp_path, verdicts, capsys):
    use_prices(monkeypatch, tmp_path, lambda day: np.full(len(day), .002), .035,
               np.random.default_rng(3))
    monkeypatch.setattr(study, "log_try", lambda *a: pytest.fail("logged"))
    assert study.main(["--no-track"]) == 0
    assert len(verdicts) == 10 and not any(v.passed for v in verdicts)
    saved = json.loads((tmp_path / "crypto" / study.SETTINGS_FILE).read_text())
    assert len(saved) == 10 * 8 and set(saved[0]) == {
        "strategy", "timeframe", "seed", "year", "params"}
    out = capsys.readouterr().out
    assert "0 of 10 pass" in out and "2017-07-01 to 2025-06-30" in out
    assert "2020-07-01 on 1d bars, 2018-07-01 on 4h bars" in out
    assert "Jul 2024 to Jun 2025" in out and "0 of 8" in out


def test_planted_trend_passes(monkeypatch, tmp_path, verdicts):
    use_prices(monkeypatch, tmp_path, lambda day: np.where(day % 260 < 150, .008, -.009), .02,
               np.random.default_rng(7), trials=15)
    study.main(["--no-track"])
    passed = dict(zip([(s, tf) for tf in bi.TIMEFRAMES for s in bi.STRATEGIES],
                      [v.passed for v in verdicts], strict=True))
    assert passed["ema_crossover", "1d"] and passed["donchian_breakout", "1d"], passed
    assert not passed["rsi_reversion", "1d"]


def test_logged_apart(tmp_path):
    import mlflow

    from backtester.tracking.mlflow_log import tracking_uri
    root = tmp_path / "data"
    settings = Settings(root, HoldoutSettings(datetime(2025, 7, 1, tzinfo=UTC), root / "log"))
    a = run_of(1)
    t = study.Try("macd", "4h", {(0, 2017): {"x": 1.5}, (0, 2018): None}, a, [a], a, a, a,
                  study.judge(a, a, a, .995))
    run_id = study.log_try(t, settings)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).name.endswith(study.EXPERIMENT)
    assert run.data.params["strategy"] == "macd" and run.data.params["passed"] == "False"
    assert {f.path for f in client.list_artifacts(run_id)} == {
        "daily_returns.csv", "settings.json"}


def test_main_options(capsys):
    with pytest.raises(SystemExit):
        study.main(["--help"])
    assert [w for w in capsys.readouterr().out.split() if w.startswith("--")] == [
        "--help", "--no-track"]


def test_constants():
    assert (study.MIN_CONFIDENCE, study.SEEDS, study.TRIALS) == (.995, 20, 100)
    assert study.ETHER_FROM == {"1d": 2020, "4h": 2018}
