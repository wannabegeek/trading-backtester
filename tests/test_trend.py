import numpy as np

from backtester.data.resample import resample
from backtester.data.schema import Timeframe, with_mid
from backtester.patterns.trend import bucket_closes, trend_direction
from tests.test_dashboard import synthetic_hourly


def _ts(hourly):
    return hourly["timestamp"].dt.replace_time_zone(None).dt.cast_time_unit("us").to_numpy()


def test_trend_signs():
    ts = np.datetime64("2024-01-01", "us") + np.arange(200) * np.timedelta64(1, "h")
    close = np.concatenate([np.linspace(1.0, 2.0, 100), np.linspace(2.0, 1.0, 100)])
    for kind in ("ema", "zlema"):
        d = trend_direction(ts, close, "1h", kind=kind, period=10)
        assert d.dtype == np.int8
        assert d[50] == 1 and d[90] == 1
        assert d[190] == -1
    flat = trend_direction(ts, np.ones(200), "1h", kind="ema", period=10)
    assert (flat == 0).all()


def test_htf_uses_only_completed_buckets():
    hourly = synthetic_hourly(years=0.2)
    ts = _ts(hourly)
    close = with_mid(hourly)["close"].to_numpy()
    base = trend_direction(ts, close, "1h", kind="htf_ema", period=5)
    h4 = resample(hourly, Timeframe.H4)
    # Pick a 4h bucket in the middle and corrupt all but its last hour.
    start = h4["timestamp"].dt.replace_time_zone(None).dt.cast_time_unit("us").to_numpy()[40]
    idx = np.flatnonzero(ts >= start)[:4]
    assert len(idx) == 4
    changed = close.copy()
    changed[idx[:3]] *= 1.5
    alt = trend_direction(ts, changed, "1h", kind="htf_ema", period=5)
    np.testing.assert_array_equal(base[: idx[3]], alt[: idx[3]])


def test_htf_buckets_match_resample():
    hourly = synthetic_hourly(years=0.5)
    for tf, target in (("1h", Timeframe.H4), ("4h", Timeframe.D1)):
        ref_df = with_mid(resample(hourly, target))
        src = resample(hourly, Timeframe.H4) if tf == "4h" else hourly
        sts, sclose = _ts(src), with_mid(src)["close"].to_numpy()
        got = bucket_closes(sts, sclose, tf)
        ref = ref_df["close"].to_numpy()
        # The final bucket may be incomplete; compare the complete ones.
        n = len(got)
        assert n >= len(ref) - 1
        np.testing.assert_allclose(got[: len(ref) - 1], ref[:-1])
