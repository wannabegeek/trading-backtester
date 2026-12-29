"""The crypto trend pass mark: each line, luck, and a rising market."""

from datetime import UTC, date, datetime, timedelta

import mlflow
import numpy as np
import polars as pl
import pytest

from backtester import crypto_trends_study as study
from backtester.config import HoldoutSettings, Settings
from backtester.crypto_trends import Run

N = 1800
NOISE = np.random.default_rng(3).normal(0, 0.02, N)
NOISE = (NOISE - NOISE.mean()) / NOISE.std() * 0.02
GOOD, FAIR, POOR = NOISE + 0.004, NOISE + 0.001, NOISE + 0.0002


def as_run(returns, profit=None):
    n = len(returns)
    return Run([date(2020, 1, 1) + timedelta(i) for i in range(n)], np.asarray(returns, float),
               np.ones(n), np.ones(n, int), profit or {"BTC": 1.0}, 1.0, 3)


def runs(**change):
    base = dict(rule=GOOD, hold=FAIR, bitcoin=FAIR, rule_double=GOOD, hold_double=FAIR,
                rule_without=GOOD, hold_without=FAIR)
    return {k: as_run(v) for k, v in (base | change).items()}


def missed(**change):
    v = study.judge(**runs(**change))
    assert v.passed == all(v.lines.values()) and tuple(v.lines) == study.LINES
    return [k for k, ok in v.lines.items() if not ok]


def crash(returns, at=900, size=0.7):
    out = returns.copy()
    out[at] = -size
    return out


def test_all_met():
    assert missed() == []


def test_each_line_fails_alone(monkeypatch):
    assert missed(bitcoin=NOISE + 0.006) == ["beats_bitcoin"]
    assert missed(rule_double=POOR) == ["double_costs"]
    assert missed(rule_without=POOR) == ["not_one_coin"]
    assert missed(hold=np.r_[NOISE[:900], NOISE[900:] + 0.0045]) == ["halves"]
    assert missed(hold=np.r_[NOISE[:900] + 0.0045, NOISE[900:]]) == ["halves"]
    assert missed(rule=crash(NOISE + 0.006)) == ["smaller_fall"]
    monkeypatch.setattr(study, "confidence", lambda a, b: 0.9499)
    assert missed() == ["beats_holding"]


def test_confidence_threshold(monkeypatch):
    monkeypatch.setattr(study, "confidence", lambda a, b: 0.95)
    assert missed() == []


def test_fall_limit(monkeypatch):
    assert study.MAX_FALL_RATIO == 2 / 3 and study.MIN_CONFIDENCE == 0.95
    for ours, met in ((0.40, True), (0.41, False)):
        falls = iter([ours, 0.60])
        monkeypatch.setattr(study, "worst_fall", lambda r, falls=falls: next(falls))
        assert study.judge(**runs()).lines["smaller_fall"] == met


def test_equal_is_not_better():
    assert missed(rule=FAIR) == ["beats_holding", "beats_bitcoin", "smaller_fall", "halves"]


def test_fall_is_matched_for_volatility():
    # Half as much of the same thing falls about half as far, which is not a smaller fall.
    v = study.judge(**runs(rule=FAIR / 2))
    assert not v.lines["smaller_fall"]
    rule, hold = v.figures["worst fall, matched"]
    assert rule == pytest.approx(hold)


def market(tmp_path, days=2400, coins=12, trend=0.0, drift=0.0, seed=0):
    """Made-up coins in the saved file's format, up to 30 June 2025, with a year
    of history by January 2020."""
    r = np.random.default_rng(seed)
    move = 0.4 * r.normal(0, 0.05, (days, 1)) + r.normal(0, 0.04, (days, coins)) + drift
    if trend:
        phase = np.sign(np.sin(np.arange(days)[:, None] / 40 + r.uniform(0, 6, coins)))
        move = move + trend * phase
    close = 100 * np.exp(np.cumsum(move, 0))
    open_ = np.vstack([np.full((1, coins), 100.0), close[:-1]])
    names = ["BTC", *(f"C{i:02}" for i in range(1, coins))]
    dates = [date(2025, 6, 30) - timedelta(days - 1 - i) for i in range(days)]
    df = pl.concat([pl.DataFrame({
        "symbol": n, "date": dates, "open": open_[:, j], "close": close[:, j],
        "high": np.maximum(open_, close)[:, j], "low": np.minimum(open_, close)[:, j],
        "volume": 1e7 + j}) for j, n in enumerate(names)])
    root = tmp_path / "data"
    (root / "crypto").mkdir(parents=True)
    df.write_parquet(root / "crypto" / "coins.parquet")
    return Settings(root, HoldoutSettings(datetime(2025, 7, 1, tzinfo=UTC), root / "log.jsonl",
                                          frozenset()))


def run_main(monkeypatch, settings, *args):
    monkeypatch.setattr(study, "load_settings", lambda: settings)
    seen = {}
    real = study.judge
    monkeypatch.setattr(study, "judge", lambda **k: seen.update(k, v=real(**k)) or seen["v"])
    assert study.main(list(args)) == 0
    return seen


def test_planted_trend_passes(monkeypatch, tmp_path, capsys):
    seen = run_main(monkeypatch, market(tmp_path, trend=0.02), "--no-track")
    assert seen["v"].passed
    out = capsys.readouterr().out
    assert "PASS" in out and "2020-01-01 to 2025-06-30" in out


def test_rising_market_alone_fails(monkeypatch, tmp_path, capsys):
    seen = run_main(monkeypatch, market(tmp_path, drift=0.004), "--no-track")
    assert not seen["v"].lines["beats_holding"] and "FAIL" in capsys.readouterr().out


def test_right_runs_judged(monkeypatch, tmp_path):
    settings, calls = market(tmp_path, seed=1), []
    real = study.simulate

    def spy(panel, follow, **k):
        got = real(panel, follow, **k)
        calls.append((got, follow, k))
        return got

    monkeypatch.setattr(study, "simulate", spy)
    seen = run_main(monkeypatch, settings, "--no-track")
    how = {name: next((f, k) for got, f, k in calls if got is run)
           for name, run in seen.items() if name not in ("v", "bitcoin")}
    best = max(seen["rule"].profit, key=seen["rule"].profit.get)
    assert best != max(seen["hold"].profit, key=seen["hold"].profit.get)
    assert how == {
        "rule": (True, {}), "hold": (False, {}),
        "rule_double": (True, {"cost": 0.006}), "hold_double": (False, {"cost": 0.006}),
        "rule_without": (True, {"without": (best,)}),
        "hold_without": (False, {"without": (best,)})}
    assert set(seen["bitcoin"].profit) == {"BTC"}


def test_logged(monkeypatch, tmp_path):
    settings = market(tmp_path)
    seen = run_main(monkeypatch, settings)
    client = mlflow.MlflowClient(tracking_uri=study.tracking_uri(settings))
    exp = client.get_experiment_by_name(study.EXPERIMENT)
    run, = client.search_runs([exp.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.data.metrics["sharpe"] == pytest.approx(study.sharpe(seen["rule"].returns))
    assert run.data.params["passed"] == str(seen["v"].passed)
    files = {f.path for f in client.list_artifacts(run.info.run_id)}
    assert files == {"daily_returns.csv", "chosen.csv"}


def test_main_options():
    with pytest.raises(SystemExit):
        study.main(["--cost", "0.001"])
