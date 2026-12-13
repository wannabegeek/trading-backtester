from datetime import UTC, date, datetime

import pytest

from backtester.data.dukascopy import DukascopyClient, day_url, decode_candles, point_scale
from tests.conftest import FakeDownloader, make_bi5


def test_url_uses_zero_based_month():
    url = day_url("eurusd", date(2024, 1, 2), "bid")
    assert url.endswith("/EURUSD/2024/00/02/BID_candles_min_1.bi5")
    assert "/2024/11/31/" in day_url("EURUSD", date(2024, 12, 31), "ASK")


def test_point_scale():
    assert point_scale("EURUSD") == 1e5
    assert point_scale("usdjpy") == 1e3
    with pytest.raises(ValueError):
        point_scale("NOTAPAIR")


def test_decode_round_trip():
    day = date(2024, 1, 3)  # Wednesday
    df = decode_candles(make_bi5(day, "BID"), day, 1e5)
    assert df.height == 1440
    assert df["timestamp"][0] == datetime(2024, 1, 3, tzinfo=UTC)
    assert df["timestamp"][-1] == datetime(2024, 1, 3, 23, 59, tzinfo=UTC)
    row = df.row(0, named=True)
    assert row["high"] >= max(row["open"], row["close"])
    assert row["low"] <= min(row["open"], row["close"])
    assert 1.08 < row["open"] < 1.12


def test_empty_file_means_no_data():
    assert decode_candles(b"", date(2024, 1, 3), 1e5).is_empty()


def test_hourly_bars_and_weekend_dropped(tmp_path):
    client = DukascopyClient(tmp_path, FakeDownloader())
    # Fri 5 Jan 2024 to Mon 8 Jan 2024 (exclusive): Fri, Sat, Sun
    bars = client.hourly_bars("EURUSD", date(2024, 1, 5), date(2024, 1, 8))
    ts = bars["timestamp"]
    # Friday 00:00-21:59 = 22 hours, Sunday 22:00-23:59 = 2 hours, Saturday none.
    assert bars.height == 24
    assert ts.min() == datetime(2024, 1, 5, tzinfo=UTC)
    assert not any(t.weekday() == 5 for t in ts)
    assert (bars["ask_close"] > bars["bid_close"]).all()
    assert set(bars["timeframe"]) == {"1h"}
    assert set(bars["source"]) == {"dukascopy"}
    # 60 minutes x 1.5 volume per trading hour
    assert bars["volume"][0] == pytest.approx(90.0)


def test_cache_avoids_second_download(tmp_path):
    fake = FakeDownloader()
    client = DukascopyClient(tmp_path, fake)
    client.hourly_bars("EURUSD", date(2024, 1, 3), date(2024, 1, 4))
    assert len(fake.calls) == 2  # bid + ask
    client.hourly_bars("EURUSD", date(2024, 1, 3), date(2024, 1, 4))
    assert len(fake.calls) == 2


def test_missing_day_yields_no_bars(tmp_path):
    client = DukascopyClient(tmp_path, FakeDownloader(missing={date(2024, 1, 3)}))
    assert client.hourly_bars("EURUSD", date(2024, 1, 3), date(2024, 1, 4)).is_empty()
