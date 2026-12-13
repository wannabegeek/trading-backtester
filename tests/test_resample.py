from datetime import UTC, date, datetime, timedelta

import pytest

from backtester.data.dukascopy import DukascopyClient
from backtester.data.resample import resample
from backtester.data.schema import Timeframe
from tests.conftest import FakeDownloader


def _hourly(tmp_path, start, end):
    return DukascopyClient(tmp_path, FakeDownloader()).hourly_bars("EURUSD", start, end)


def test_daily_bars_close_at_5pm_new_york_in_winter(tmp_path):
    # Sun 7 Jan to Sat 13 Jan 2024: one trading week, EST (UTC-5)
    daily = resample(_hourly(tmp_path, date(2024, 1, 7), date(2024, 1, 14)), Timeframe.D1)
    # Five sessions, Mon..Fri, each opening 17:00 NY = 22:00 UTC the evening before.
    assert daily.height == 5
    assert daily["timestamp"].to_list() == [
        datetime(2024, 1, d, 22, tzinfo=UTC) for d in (7, 8, 9, 10, 11)]


def test_daily_bars_close_at_5pm_new_york_in_summer(tmp_path):
    # July 2024 is EDT (UTC-4): sessions open 21:00 UTC. Synthetic data
    # trades Sun 22:00 UTC onwards, so Monday's session starts at 22:00.
    daily = resample(_hourly(tmp_path, date(2024, 7, 8), date(2024, 7, 13)), Timeframe.D1)
    opens = daily["timestamp"].to_list()
    assert all(t.hour == 21 for t in opens[1:])
    assert all(t.weekday() != 5 for t in opens)


def test_no_sunday_daily_bar(tmp_path):
    daily = resample(_hourly(tmp_path, date(2024, 1, 7), date(2024, 1, 9)), Timeframe.D1)
    # Sunday evening hours belong to Monday's session (bar opens Sunday 22:00 UTC).
    assert daily["timestamp"][0] == datetime(2024, 1, 7, 22, tzinfo=UTC)
    assert daily.height == 2


def test_four_hour_bars_nest_in_daily(tmp_path):
    hourly = _hourly(tmp_path, date(2024, 1, 8), date(2024, 1, 11))
    h4 = resample(hourly, Timeframe.H4)
    daily = resample(hourly, Timeframe.D1)
    # 4h bars open at 22, 02, 06, 10, 14, 18 UTC in winter.
    assert {t.hour for t in h4["timestamp"]} <= {22, 2, 6, 10, 14, 18}
    assert h4["volume"].sum() == pytest.approx(hourly["volume"].sum())
    assert daily["volume"].sum() == pytest.approx(hourly["volume"].sum())
    for row in daily.iter_rows(named=True):
        day_end = row["timestamp"] + timedelta(days=1)
        inside = h4.filter((h4["timestamp"] >= row["timestamp"])
                           & (h4["timestamp"] < day_end))
        assert 1 <= inside.height <= 6  # the last session in the range is partial
        assert row["bid_high"] == inside["bid_high"].max()
        assert row["bid_low"] == inside["bid_low"].min()
        assert row["bid_open"] == inside["bid_open"][0]
        assert row["bid_close"] == inside["bid_close"][-1]


def test_resample_rejects_non_hourly(tmp_path):
    daily = resample(_hourly(tmp_path, date(2024, 1, 8), date(2024, 1, 9)), Timeframe.D1)
    with pytest.raises(ValueError):
        resample(daily, Timeframe.H4)
