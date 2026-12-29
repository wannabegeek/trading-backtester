"""Hourly bitcoin and ether bars: paging, gaps, bad data and the reserve."""

import http.client
import json
import re
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from backtester.config import HoldoutSettings, Settings
from backtester.data import crypto
from backtester.data.holdout import HoldoutAccessError

HOUR = timedelta(hours=1)
CUTOFF = datetime(2025, 7, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def short_history(monkeypatch):
    monkeypatch.setattr(crypto, "MARKETS", {"BTCUSD": CUTOFF - 2500 * HOUR})
    monkeypatch.setattr(crypto, "PAUSE", 0)
    monkeypatch.setattr(crypto, "RETRY_WAIT", 0)


def make_settings(tmp_path, reserved=()):
    root = tmp_path / "data"
    return Settings(root, HoldoutSettings(CUTOFF, root / "log.jsonl", frozenset(reserved)))


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


def price(ts):
    return 100 + (ts // 3600) % 977


def source(missing=(), change=None, extra=False, fail=0):
    """A fake exchange that, like the real one, returns ``limit`` rows ending at ``end``."""
    urls, left = [], [fail]

    def get(url):
        urls.append(url)
        if left[0]:
            left[0] -= 1
            raise OSError("no answer")
        q = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", url)}
        stamps = [q["end"] - 3600 * i for i in range(q["limit"])][::-1]
        if extra:  # rows nobody asked for, some of them reserved
            stamps += [int(CUTOFF.timestamp()) + 3600 * i for i in range(5)]
        rows = []
        for t in stamps:
            if datetime.fromtimestamp(t, UTC) in missing:
                continue
            p = price(t)
            row = dict(timestamp=t, open=p, high=p + 1, low=p - 1, close=p, volume=2)
            rows.append({k: str(v) for k, v in {**row, **(change or {})}.items()})
        return json.dumps({"data": {"ohlc": rows}}).encode()

    get.urls = urls
    return get


def test_pages_joined(settings):
    get = source()
    assert crypto.download("BTCUSD", settings, get) == []
    df = crypto.load_crypto("BTCUSD", settings)
    assert len(get.urls) == 3
    assert df["timestamp"].to_list() == [CUTOFF - (2500 - i) * HOUR for i in range(2500)]
    assert df["close"].to_list() == [price(int(t.timestamp())) for t in df["timestamp"]]


def test_never_asks_past_cutoff(settings):
    get = source()
    crypto.download("BTCUSD", settings, get)
    ends = [int(re.search(r"end=(\d+)", u)[1]) for u in get.urls]
    assert max(ends) == int(CUTOFF.timestamp()) - 3600


def test_reserved_rows_dropped(settings):
    crypto.download("BTCUSD", settings, source(extra=True))
    path = settings.data_root / "crypto" / "BTCUSD.parquet"
    saved = pl.read_parquet(path)
    assert saved["timestamp"].max() < CUTOFF
    late = saved.tail(1).with_columns(pl.lit(CUTOFF).cast(saved["timestamp"].dtype)
                                      .alias("timestamp"))
    pl.concat([saved, late]).write_parquet(path)
    assert crypto.load_crypto("BTCUSD", settings)["timestamp"].max() < CUTOFF


def test_missing_hours_filled(settings):
    gone = [CUTOFF - 1200 * HOUR, CUTOFF - 1199 * HOUR]
    late = [CUTOFF - 2500 * HOUR, CUTOFF - 1 * HOUR]  # the very first and last hours
    assert crypto.download("BTCUSD", settings, source(missing=gone + late)) == [
        (late[0], 1), (gone[0], 2), (late[1], 1)]
    df = crypto.load_crypto("BTCUSD", settings)
    assert len(df) == 2500
    before = df.filter(pl.col("timestamp") == gone[0] - HOUR)["close"].item()
    for row in df.filter(pl.col("timestamp").is_in(gone)).iter_rows(named=True):
        assert row["volume"] == 0
        assert {row[k] for k in ("open", "high", "low", "close")} == {before}


@pytest.mark.parametrize("hours", [
    range(1, 31),        # stops early
    range(2470, 2501),   # starts late
    range(1000, 1200),   # a long hole
])
def test_short_download_raises_and_keeps_old_file(settings, hours):
    crypto.download("BTCUSD", settings, source())
    path = settings.data_root / "crypto" / "BTCUSD.parquet"
    old = path.read_bytes()
    with pytest.raises(ValueError, match="incomplete"):
        crypto.download("BTCUSD", settings, source(missing=[CUTOFF - i * HOUR for i in hours]))
    assert path.read_bytes() == old


def test_retry_then_fail(settings):
    crypto.download("BTCUSD", settings, source(fail=3))
    with pytest.raises(OSError, match="no answer"):
        crypto.download("BTCUSD", settings, source(fail=4))


def test_cut_off_answer_is_retried(settings):
    good, calls = source(), []

    def get(url):
        calls.append(url)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"")
        return good(url)

    assert crypto.download("BTCUSD", settings, get) == []


def test_reserved_market_refused(tmp_path):
    settings = make_settings(tmp_path, ["BTCUSD"])
    with pytest.raises(HoldoutAccessError):
        crypto.download("BTCUSD", settings, source())
    with pytest.raises(HoldoutAccessError):
        crypto.load_crypto("BTCUSD", settings)


@pytest.mark.parametrize("change", [{"low": 0}, {"low": -5}, {"high": 1}, {"open": 5000},
                                    {"close": "nan"}, {"volume": -1}])
def test_bad_prices_rejected(settings, change):
    with pytest.raises(ValueError, match="bad prices"):
        crypto.download("BTCUSD", settings, source(change=change))


def test_daily_closes_use_the_last_real_trade():
    t0 = datetime(2024, 1, 1, tzinfo=UTC)
    rows = [(t0 + i * HOUR, 10.0 + i, 1.0) for i in range(72)]
    rows[23] = (rows[23][0], 999.0, 0.0)                            # empty last hour
    rows[24:48] = [(t, 888.0, 0.0) for t, _, _ in rows[24:48]]      # a whole empty day
    bars = pl.DataFrame(rows, schema=["timestamp", "close", "volume"], orient="row")
    got = crypto.daily_closes(bars)
    assert got["date"].to_list() == [date(2024, 1, d) for d in (1, 2, 3)]
    assert got["close"].to_list() == [32.0, 32.0, 81.0]


def test_compare_closes():
    a = pl.DataFrame({"date": [date(2024, 1, d) for d in (1, 2, 3)], "close": [100.0, 110, 120]})
    b = pl.DataFrame({"date": [date(2024, 1, d) for d in (2, 3, 4)], "close": [100.0, 120, 9]})
    got = crypto.compare_closes(a, b)
    assert got["date"].to_list() == [date(2024, 1, 2), date(2024, 1, 3)]
    assert got["diff_pct"].to_list() == pytest.approx([10, 0])


def test_coinbase_never_asks_past_cutoff(settings):
    urls = []

    def get(url):
        urls.append(url)
        first, last = map(datetime.fromisoformat,
                          re.findall(r"=(\d{4}-\d\d-\d\dT[^&]+)", url))
        days = [first + timedelta(i) for i in range((last - first).days + 1)]
        days.append(CUTOFF)  # a reserved day it wasn't asked for
        return json.dumps([[int(d.timestamp()), 1, 3, 2, 2.5, 9] for d in days[::-1]]).encode()

    got = crypto.coinbase_closes(settings, get)
    assert got["date"][0] == date(2016, 1, 1)
    assert got["date"][-1] == date(2025, 6, 30)
    assert len(got) == got["date"].n_unique() == (date(2025, 6, 30) - date(2016, 1, 1)).days + 1
    assert max(re.search(r"end=(\S{10})", u)[1] for u in urls) == "2025-06-30"


def hourly(prices, start=datetime(2024, 3, 9, tzinfo=UTC), empty=()):
    """Bars from (open, high, low, close); ``empty`` hours have no trades."""
    o, h, low, c = zip(*prices, strict=True)
    return pl.DataFrame({
        "timestamp": [start + i * HOUR for i in range(len(prices))],
        "open": o, "high": h, "low": low, "close": c,
        "volume": [0. if i in empty else 1. for i in range(len(prices))]},
        schema=crypto.SCHEMA)


def ramp(n):
    return [(100. + i, 103. + i, 98. + i, 101. + i) for i in range(n)]


@pytest.mark.parametrize("timeframe, hours", [("4h", 4), ("1d", 24)])
def test_bars_add_up(timeframe, hours):
    m = crypto.crypto_market(hourly(ramp(48)), "BTCUSD", timeframe)
    first = [100. + i for i in range(0, 48, hours)]
    assert (m.instrument, m.timeframe) == ("BTCUSD", timeframe)
    assert m.open.tolist()[:-1] == first
    assert m.high.tolist()[:-1] == [p + hours - 1 + 3 for p in first]
    assert m.low.tolist()[:-1] == [p - 2 for p in first]
    assert m.close.tolist()[:-1] == [p + hours for p in first]
    assert m.spread_open.abs().sum() == 0


def test_bars_start_at_midnight_utc():
    # US clocks changed on 10 March 2024; UTC bars must not move.
    m = crypto.crypto_market(hourly(ramp(72)), "BTCUSD", "1d")
    assert [str(t)[:16] for t in m.timestamps] == [
        f"2024-03-{d:02}T00:00" for d in (9, 10, 11, 12)]
    m = crypto.crypto_market(hourly(ramp(72)), "BTCUSD", "4h")
    assert {int(str(t)[11:13]) for t in m.timestamps} == {0, 4, 8, 12, 16, 20}


def test_empty_first_hour():
    prices = ramp(8)
    prices[4] = (1., 999., 1., 1.)    # no trade, so none of this counts
    m = crypto.crypto_market(hourly(prices, empty=[4]), "BTCUSD", "4h")
    assert (m.open[1], m.high[1], m.low[1], m.close[1]) == (105, 110, 103, 108)


def test_empty_bar_left_out():
    m = crypto.crypto_market(hourly(ramp(12), empty=[4, 5, 6, 7]), "BTCUSD", "4h")
    assert [str(t)[11:13] for t in m.timestamps] == ["00", "08", "12"]
    assert m.open.tolist() == [100, 108, 112]


def test_closing_bar():
    m = crypto.crypto_market(hourly(ramp(8)), "BTCUSD", "4h")
    assert len(m) == 3 and str(m.timestamps[-1])[11:13] == "08"
    assert {float(x[-1]) for x in (m.open, m.high, m.low, m.close)} == {108.}


def test_other_timeframes_refused():
    with pytest.raises(ValueError, match="1h"):
        crypto.crypto_market(hourly(ramp(8)), "BTCUSD", "1h")
