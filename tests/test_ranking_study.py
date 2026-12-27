"""The currency ranking study: pass mark, details, logging."""

import math
from datetime import UTC, date, datetime, timedelta

import mlflow
import numpy as np
import polars as pl
import pytest

from backtester import ranking_study as study
from backtester.data.macro import CURRENCIES
from backtester.metrics.deflated import expected_max_sharpe
from backtester.ranking import RULES, MonthlyRun
from backtester.tracking.mlflow_log import tracking_uri
from backtester.tracking.runs import list_runs

MONTHS = np.arange(np.datetime64("2000-02"), np.datetime64("2025-07"))  # 305
FREE = {c: dict.fromkeys(range(1999, 2027), 0.0) for c in CURRENCIES[1:]}


def monthly(net, spot=None, cut=None):
    z = np.zeros(net.size)
    cut = z if cut is None else cut
    spot = net + cut if spot is None else spot
    return MonthlyRun("carry", MONTHS[:net.size], np.zeros((net.size, 8)), spot, z, cut, z,
                      spot - cut)


def exact(sharpe, n=305, seed=0):
    """Monthly returns with exactly this Sharpe, spread evenly through the period."""
    x = np.random.default_rng(seed).normal(size=(5, n // 5))
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    x = x.ravel() / x.std(ddof=1)
    return (x + sharpe / math.sqrt(12)) * 0.02


def judge(monkeypatch, net, without=None, score=None):
    tried = []

    def fake(rule, values, rates, spreads, exclude=None):
        tried.append(exclude)
        return monthly(net if exclude is None else (without or {}).get(exclude, net))

    monkeypatch.setattr(study, "run_rule", fake)
    if score is not None:
        monkeypatch.setattr(study, "probabilistic_sharpe", lambda *a: score)
    v = study.judge("carry", None, None, None)
    v.tried = tried
    return v


def failing(v):
    assert tuple(v.lines) == study.LINES
    return [k for k, ok in v.lines.items() if not ok]


def test_line_sharpe_and_deflated(monkeypatch):
    v = judge(monkeypatch, exact(0.40))
    assert v.sharpe == pytest.approx(0.40)
    assert failing(v) == ["sharpe", "deflated"] and not v.passed
    v = judge(monkeypatch, exact(0.70))
    assert failing(v) == [] and v.passed


def test_each_score_line_alone(monkeypatch):
    v = judge(monkeypatch, exact(0.70), score=0.94)
    assert failing(v) == ["deflated"] and not v.passed
    v = judge(monkeypatch, exact(0.49), score=0.96)
    assert failing(v) == ["sharpe"] and not v.passed


def test_counts_three_rules(monkeypatch):
    seen = []
    monkeypatch.setattr(study, "probabilistic_sharpe", lambda *a: seen.append(a) or 0.99)
    judge(monkeypatch, exact(0.70))
    assert seen[0][1] == pytest.approx(expected_max_sharpe(3, 12 / 305) / math.sqrt(12))
    assert seen[0][0] == pytest.approx(0.70 / math.sqrt(12)) and seen[0][2] == 305


def shifted(start, stop, total):
    """A strong series whose months in [start, stop) add up to ``total``."""
    net = exact(1.5)
    part = (MONTHS >= np.datetime64(start)) & (MONTHS < np.datetime64(stop))
    net[part] += (total - net[part].sum()) / part.sum()
    return net


def test_line_halves(monkeypatch):
    # 305 months: the midpoint is October 2012.
    v = judge(monkeypatch, shifted("2000-02", "2012-10", -0.01), score=0.99)
    assert failing(v) == ["halves"]
    net = shifted("2012-10", "2025-07", -0.01)
    net[(MONTHS >= np.datetime64("2011-01")) & (MONTHS < np.datetime64("2012-10"))] += 0.01
    v = judge(monkeypatch, net, score=0.99)
    assert failing(v) == ["halves"]


def test_line_since_2011(monkeypatch):
    net = shifted("2011-01", "2012-10", -1.0)
    net[MONTHS < np.datetime64("2011-01")] += 0.01
    net[MONTHS >= np.datetime64("2012-10")] += (0.9 - net[MONTHS >= np.datetime64("2012-10")]
                                               .sum()) / 153
    net[MONTHS == np.datetime64("2010-12")] += 0.5  # must not count
    monkeypatch.setattr(study, "MIN_SHARPE", 0.0)
    v = judge(monkeypatch, net, score=0.99)
    assert failing(v) == ["since_2011"]


def test_line_drop_one(monkeypatch):
    v = judge(monkeypatch, exact(0.70), without={"USD": exact(-0.05)})
    assert failing(v) == ["drop_one"] and not v.passed
    assert v.tried == [None, *CURRENCIES]
    assert v.without["USD"] < 0 < v.without["CAD"]


# ---- made-up markets, start to finish ---------------------------------------

def market(rates, noise=0.002, seed=0):
    n = (date(2025, 6, 30) - date(1999, 1, 4)).days + 1
    days = [date(1999, 1, 4) + timedelta(i) for i in range(n)]
    weekdays = [d for d in days if d.weekday() < 5]
    steps = np.random.default_rng(seed).normal(0, noise, (len(weekdays), 8))
    prices = np.exp(np.cumsum(steps, axis=0))
    prices[:, 0] = 1.0
    return (pl.DataFrame({"date": weekdays, **{c: prices[:, i] for i, c in enumerate(CURRENCIES)}}),
            pl.DataFrame({"date": days, **{c: [r] * n for c, r in
                                           zip(CURRENCIES, rates, strict=True)}}))


def test_planted_carry_passes():
    v = study.judge("carry", *market((3.0, 7, 6, 0, 0.5, 6.5, 2, 1)), FREE)
    assert v.lines == dict.fromkeys(study.LINES, True) and v.passed
    assert v.gross_sharpe > v.sharpe


@pytest.mark.parametrize("rule", RULES)
def test_no_effect_fails(rule):
    assert not study.judge(rule, *market([2.0] * 8), FREE).passed


# ---- details, logging, command ----------------------------------------------

def test_details(monkeypatch):
    net = np.zeros(305)
    net[0], net[1], net[2], net[3] = 0.10, -0.20, -0.10, 0.05  # falls to 0.8 x 0.9 of the peak
    crisis = (MONTHS >= np.datetime64("2008-08")) & (MONTHS <= np.datetime64("2009-01"))
    net[crisis] = [0.01, -0.01, -0.02, 0, 0, 0.01]
    net[MONTHS == np.datetime64("2009-02")] = 0.02
    cut = np.full(305, 0.0004)
    run = monthly(net, cut=cut)
    d = study.details(run)
    assert d["worst_fall_pct"] == pytest.approx(28.0)
    assert d["crisis_2008_pct"] == pytest.approx((1.01 * 0.99 * 0.98 * 1.01 - 1) * 100)
    assert d["net_pct_yr"] == pytest.approx(net.sum() / (305 / 12) * 100)
    assert d["cut_pct_yr"] == pytest.approx(0.0004 * 12 * 100)
    scale = d["break_even_cut_pct"] / 0.5
    left = run.spot + run.interest - run.trading - cut * scale
    assert left.sum() == pytest.approx(0, abs=1e-12)


def test_worst_fall_counts_the_first_month():
    net = np.zeros(305)
    net[0] = -0.10
    assert study.details(monthly(net))["worst_fall_pct"] == pytest.approx(10.0)


def test_logged_apart(settings):
    values, rates = market((3.0, 7, 6, 0, 0.5, 6.5, 2, 1))
    v = study.judge("carry", values, rates, FREE)
    run_id = study.log_study(v, study.run_rule("carry", values, rates, FREE), settings)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).name == "ranking_study"
    assert run.data.metrics["sharpe"] == pytest.approx(v.sharpe)
    assert run.data.params["passed"] == "True"
    path = client.download_artifacts(run_id, "monthly_returns.csv")
    df = pl.read_csv(path)
    assert df.height == 305 and {"month", "net", "weight_EUR"} <= set(df.columns)
    assert len(list_runs(settings)) == 0


def test_main_has_no_tuning_options(capsys):
    with pytest.raises(SystemExit):
        study.main(["--help"])
    text = capsys.readouterr().out
    assert {w.strip("[],") for w in text.split() if w.strip("[],").startswith("--")} == {
        "--help", "--no-track"}


def test_main_respects_reserve(monkeypatch, capsys):
    calls = []

    def fake_load(instrument, timeframe, **kw):
        calls.append((instrument, timeframe, kw))
        ts = pl.datetime_range(datetime(2010, 1, 4, tzinfo=UTC), datetime(2025, 6, 30, tzinfo=UTC),
                               "1h", eager=True, time_unit="us")
        return pl.DataFrame({"timestamp": ts}).with_columns(close=pl.lit(1.0),
                                                             spread=pl.lit(1e-4))

    monkeypatch.setattr(study, "load_bars", fake_load)
    monkeypatch.setattr(study, "load_macro",
                        lambda settings: market((3.0, 7, 6, 0, 0.5, 6.5, 2, 1)))
    assert study.main(["--no-track"]) == 0
    assert sorted(c[0] for c in calls) == ["AUDUSD", "EURUSD", "GBPUSD", "NZDUSD", "USDCAD",
                                           "USDCHF", "USDJPY"]
    assert all(c[1] == "1h" and set(c[2]) == {"settings"} for c in calls)
    text = capsys.readouterr().out
    assert "2000-02 to 2025-06, 305 months" in text
    assert all(rule in text for rule in RULES)
