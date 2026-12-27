"""The zone volume study: comparison, pass mark, logging."""

from datetime import UTC, datetime, timedelta

import mlflow
import numpy as np
import polars as pl
import pytest

from backtester import zone_volume_study as study
from backtester.tracking.mlflow_log import tracking_uri
from backtester.tracking.runs import list_runs
from backtester.zone_volume import SCHEMA

PAIRS = study.PAIRS
START = datetime(2010, 1, 4, tzinfo=UTC)
END = datetime(2025, 6, 30, tzinfo=UTC)
MID = START + (END - START) / 2


def events(value, *, n=3000, seed=0, size=None, heavy=None, pairs=PAIRS, kind="reject"):
    """``n`` events per pair; ``value(heavy, size, year, pair, rng)`` gives every result."""
    out = []
    for i, pair in enumerate(pairs):
        rng = np.random.default_rng([seed, i])
        hv = rng.random(n) < 0.3 if heavy is None else heavy(rng, n)
        sz = rng.uniform(0.5, 3.5, n) if size is None else size(rng, hv)
        when = pl.Series([START + (END - START) * float(u) for u in np.sort(rng.random(n))])
        v = value(hv, sz, when.dt.year().to_numpy(), pair, rng)
        out.append(pl.DataFrame({
            "pair": pair, "bar": np.arange(n), "time": when.dt.cast_time_unit("us"), "side": 1,
            "close_at": kind, "heavy": hv, "size": sz, "reversal": v, "reversal_gross": v + 0.1,
            "ema_trade": v, "ema_gross": v + 0.1, "ema_exit": "target",
            "breakdown": v, "breakdown_gross": v + 0.1}).cast(SCHEMA))
    return pl.concat(out)


def noisy(mean):
    return lambda hv, sz, yr, pair, rng: mean(hv, sz, yr, pair) + rng.normal(0, 1, hv.size)


GOOD = noisy(lambda hv, sz, yr, pair: np.where(hv, 0.3, -0.1))


def failing(v):
    assert tuple(v.lines) == study.LINES
    return [k for k, ok in v.lines.items() if not ok]


# ---- the comparison ---------------------------------------------------------

def table(rows):
    return pl.DataFrame(rows, schema=["heavy", "size", "x"], orient="row").with_columns(
        time=pl.lit(START))


def test_reweighting_by_hand():
    rows = [(True, 0.5, 1.0), (True, 2.5, 4.0), (True, 2.5, 6.0), (True, 2.9, 5.0),
            (False, 0.9, 0.0), (False, 0.1, 2.0), (False, 0.1, 1.0), (False, 2.0, 3.0)]
    # Heavy mean 4. Normal bands: 1.0 below 1 ATR and 3.0 from 2 to 3, weighted 1/4 and 3/4.
    heavy, normal, left_out = study.means(table(rows), "x")
    assert (heavy, normal, left_out) == (pytest.approx(4.0), pytest.approx(2.5), 0)
    assert study.excess(table(rows), "x") == pytest.approx(1.5)
    # A heavy bar in a band with no normal ones is left out, and counted.
    assert study.means(table([*rows, (True, 3.0, 99.0)]), "x") == (
        pytest.approx(4.0), pytest.approx(2.5), 1)
    assert np.isnan(study.excess(table(rows[:4]), "x"))


def test_size_only_effect_fails():
    def size(rng, hv):  # heavy bars are bigger
        return np.where(hv, rng.uniform(1.5, 4, hv.size), rng.uniform(0.5, 3.2, hv.size))

    band = noisy(lambda hv, sz, yr, pair: 0.3 * np.digitize(sz, study.BANDS))
    e = events(band, size=size)
    plain = e.group_by("heavy").agg(pl.col("reversal").mean()).sort("heavy")["reversal"]
    assert plain[1] - plain[0] > 0.2
    v = study.judge("reversal", e, MID)
    assert not v.lines["beats_normal"] and not v.passed
    assert abs(v.heavy_mean - v.normal_mean) < 0.05


def test_confidence_repeatable():
    e = events(GOOD, n=400)
    assert study.confidence(e, "reversal") == study.confidence(e, "reversal") > 0.99
    level = np.mean([study.confidence(events(noisy(lambda hv, sz, yr, pair: 0.0), n=400, seed=s),
                                      "reversal") for s in range(12)])
    assert 0.3 < level < 0.7


def test_weeks_kept_together():
    weak = noisy(lambda hv, sz, yr, pair: np.where(hv, 0.04, 0.0))
    single = events(weak, n=800, pairs=PAIRS[:1], seed=1)
    copies = pl.concat([single.with_columns(pair=pl.lit(p)) for p in PAIRS])
    one, seven = study.confidence(single, "reversal"), study.confidence(copies, "reversal")
    assert 0.6 < one < 0.98
    assert seven == pytest.approx(one, abs=0.01)


# ---- the pass mark ----------------------------------------------------------

def test_good_table_passes():
    v = study.judge("reversal", events(GOOD), MID)
    assert failing(v) == [] and v.passed and v.pairs_better == 7
    assert v.n_heavy + v.n_normal == 21000


def test_line_beats_normal_alone(monkeypatch):
    monkeypatch.setattr(study, "confidence", lambda *a, **k: 0.983)
    v = study.judge("reversal", events(GOOD), MID)
    assert failing(v) == ["beats_normal"] and not v.passed
    monkeypatch.setattr(study, "confidence", lambda *a, **k: 0.984)
    assert study.judge("reversal", events(GOOD), MID).passed


def test_line_profitable_alone():
    v = study.judge("reversal", events(noisy(
        lambda hv, sz, yr, pair: np.where(hv, -0.1, -0.5))), MID)
    assert failing(v) == ["profitable"]


@pytest.mark.parametrize("bad, fails", [(3, ["pairs"]), (2, [])])
def test_line_pairs_alone(bad, fails):
    v = study.judge("reversal", events(noisy(lambda hv, sz, yr, pair: np.where(
        hv, -0.2 if pair in PAIRS[:bad] else 0.6, 0.0))), MID)
    assert v.pairs_better == 7 - bad and failing(v) == fails


@pytest.mark.parametrize("early", [True, False])
def test_line_halves_alone(early):
    v = study.judge("reversal", events(noisy(lambda hv, sz, yr, pair: np.where(
        hv, np.where((yr < 2017) == early, -0.2, 0.8), 0.0))), MID)
    assert failing(v) == ["halves"]


def test_right_events_for_each_question():
    good, bad = events(GOOD), events(noisy(lambda hv, sz, yr, pair: np.where(hv, -1.0, 0.0)))
    e = pl.concat([good, bad.with_columns(close_at=pl.lit("break")),
                   bad.with_columns(close_at=pl.lit("inside"))])
    assert study.judge("reversal", e, MID).passed and study.judge("ema", e, MID).passed
    assert not study.judge("breakdown", e, MID).passed
    # Rejections with no EMA trade don't count towards it.
    half = good.with_columns(ema_trade=pl.when(pl.col("bar") % 2 == 0).then("ema_trade"))
    v = study.judge("ema", half, MID)
    assert v.n_heavy + v.n_normal == 10500


# ---- made-up markets, start to finish ---------------------------------------

def market(pair, planted=0.0, n=30000, seed=0):
    """Random hourly bars swinging inside a range. With ``planted``, price drifts away for 24
    bars after every heavy-volume rejection the finder reports."""
    rng = np.random.default_rng([seed, PAIRS.index(pair)])
    step = rng.normal(0, 1e-3, n)
    c = np.empty(n)
    x = 0.0
    for i in range(n):
        x = 0.98 * x + step[i]
        c[i] = 1 + x
    o = np.r_[1.0, c[:-1]]
    h = np.maximum(o, c) + rng.exponential(5e-4, n)
    lo = np.minimum(o, c) - rng.exponential(5e-4, n)
    vol = rng.lognormal(0, 0.6, n)
    times = [START + timedelta(hours=i) for i in range(n)]

    def bars(o, h, lo, c):
        return pl.DataFrame({
            "instrument": pair, "timeframe": "1h", "open": o, "high": h, "low": lo, "close": c,
            "timestamp": pl.Series(times).dt.cast_time_unit("us"), "volume": vol,
            "ask_open": o + 2e-5, "bid_open": o - 2e-5})

    b = bars(o, h, lo, c)
    done = 0
    while planted:  # one entry at a time: a drift changes the prices later entries see
        e = study.find_entries(b).filter((pl.col("bar") > done) & pl.col("heavy")
                                         & (pl.col("close_at") == "reject"))
        if e.is_empty() or done > 6000:
            break
        t, side = e["bar"][0], e["side"][0]
        ramp = np.clip(np.arange(n) - t, 0, 24) / 24 * planted * side
        ramp[t + 25:] *= np.maximum(0, 1 - np.arange(1, n - t - 24) / 200)
        before = np.r_[0.0, ramp[:-1]]
        o, h, lo, c = o + before, h + np.maximum(ramp, before), lo + np.minimum(ramp, before), (
            c + ramp)
        b, done = bars(o, h, lo, c), t
    return b


def test_planted_effect_found():
    b = [market(p, planted=0.012, n=7000) for p in PAIRS]
    e = pl.concat([study.find_entries(x) for x in b])
    v = study.judge("reversal", e, b[0]["timestamp"][3500])
    assert v.passed, v


def test_no_effect_fails():
    b = {p: market(p, n=12000) for p in PAIRS}
    e = pl.concat([study.find_entries(x) for x in b.values()])
    assert not any(study.judge(q, e, START + timedelta(hours=6000)).passed
                   for q in study.QUESTIONS)


# ---- logging and the command ------------------------------------------------

def test_logged_apart(settings):
    e = events(GOOD, n=300)
    v = study.judge("ema", e, MID)
    run_id = study.log_study(v, e, settings)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri(settings))
    run = client.get_run(run_id)
    assert client.get_experiment(run.info.experiment_id).name == "zone_volume_study"
    assert run.data.params["question"] == "ema"
    assert run.data.metrics["heavy_mean"] == pytest.approx(v.heavy_mean)
    assert [a.path for a in client.list_artifacts(run_id)] == ["entries.csv"]
    assert list_runs(settings) == []


def test_main_respects_reserve(monkeypatch, capsys):
    calls = []

    def fake_load(instrument, timeframe, **kw):
        calls.append((instrument, timeframe, set(kw)))
        return market(instrument, n=4000)

    monkeypatch.setattr(study, "load_bars", fake_load)
    assert study.main(["--no-track"]) == 0
    assert calls == [(p, "1h", {"settings"}) for p in PAIRS]
    text = capsys.readouterr().out
    assert all(q in text for q in study.QUESTIONS)


def test_main_has_no_tuning_options(capsys):
    with pytest.raises(SystemExit):
        study.main(["--help"])
    words = {w.strip("[],") for w in capsys.readouterr().out.split()}
    assert {w for w in words if w.startswith("--")} == {"--help", "--no-track"}


def test_broken_result_is_an_error():
    e = events(GOOD, n=50).with_columns(
        reversal=pl.when(pl.col("bar") == 3).then(float("nan")).otherwise("reversal"))
    with pytest.raises(ValueError, match="reversal"):
        study.judge("reversal", e, MID)


def test_halves_split_at_the_middle():
    e = events(noisy(lambda hv, sz, yr, pair: np.where(hv, np.where(yr < 2017, -0.2, 0.8), 0.0)))
    assert not study.judge("reversal", e, MID).lines["halves"]
    assert not study.judge("reversal", e, START).lines["halves"]  # no first half at all


def test_details_show_the_right_column():
    e = events(lambda hv, sz, yr, pair, rng: np.where(hv, 1.0, 0.0), n=200)
    inside = e.with_columns(close_at=pl.lit("inside"), breakdown=-pl.col("breakdown"))
    d = {r["what"]: r for r in study.details_table(pl.concat([e, inside]), {}).to_dicts()}
    assert d["reversal, before costs"]["heavy"] == pytest.approx(1.1)
    assert d["closed inside, reversal"]["heavy"] == pytest.approx(1.0)
    assert d["closed inside, breakdown"]["heavy"] == pytest.approx(-1.0)
    assert study.RESAMPLES == 10_000
