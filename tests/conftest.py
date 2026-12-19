"""Shared fixtures: synthetic Dukascopy files and isolated settings."""

from __future__ import annotations

import lzma
import math
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from backtester.config import HoldoutSettings, Settings
from backtester.data.dukascopy import RECORD


def make_bi5(day: date, side: str, scale: float = 1e5, base: float = 1.1,
             trading: bool | None = None) -> bytes:
    """Build a day's .bi5 minute-candle file in Dukascopy's format.

    Prices follow a smooth deterministic path; the ask is 1 pip above the bid.
    Weekend days (Sat, and Sun before 22:00 UTC, and Fri after 22:00 UTC) get
    flat zero-volume candles, as Dukascopy publishes them.
    """
    spread = 0.0001 if side == "ASK" else 0.0
    records = []
    for minute in range(1440):
        t = datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp() + minute * 60
        price = base + 0.01 * math.sin(t / 50_000) + spread
        wd, hour = day.weekday(), minute // 60
        closed = wd == 5 or (wd == 6 and hour < 22) or (wd == 4 and hour >= 22)
        if trading is not None:
            closed = not trading
        o = round(price * scale)
        if closed:
            records.append(RECORD.pack(minute * 60, o, o, o, o, 0.0))
        else:
            h, lo = o + 3, o - 2
            c = o + 1
            records.append(RECORD.pack(minute * 60, o, c, lo, h, 1.5))
    return lzma.compress(b"".join(records), format=lzma.FORMAT_ALONE)


def make_hour_bi5(year: int, month: int, side: str, scale: float = 1e5) -> bytes:
    """Build a month's .bi5 hourly-candle file by aggregating make_bi5's minutes.

    Timestamps are seconds from the start of the month, as Dukascopy writes
    them, so hourly and minute data describe exactly the same prices.
    """
    month_start = datetime(year, month, 1, tzinfo=UTC)
    records = []
    day = date(year, month, 1)
    while day.month == month:
        raw = lzma.decompress(make_bi5(day, side, scale))
        minutes = [RECORD.unpack_from(raw, i) for i in range(0, len(raw), RECORD.size)]
        day_offset = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()
                         - month_start.timestamp())
        for hour in range(24):
            block = minutes[hour * 60:(hour + 1) * 60]
            records.append(RECORD.pack(
                day_offset + hour * 3600,
                block[0][1],                    # open
                block[-1][2],                   # close
                min(r[3] for r in block),       # low
                max(r[4] for r in block),       # high
                sum(r[5] for r in block),       # volume
            ))
        day = date.fromordinal(day.toordinal() + 1)
    return lzma.compress(b"".join(records), format=lzma.FORMAT_ALONE)


class FakeDownloader:
    """Serves synthetic day (minute) and month (hourly) files and counts calls.

    Days in ``missing`` and months (first-of-month dates) in ``missing_months``
    are served empty, as a 404 would be.
    """

    def __init__(self, scale: float = 1e5, missing: set[date] | None = None,
                 missing_months: set[date] | None = None):
        self.calls: list[str] = []
        self.scale = scale
        self.missing = missing or set()
        self.missing_months = missing_months or set()

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        parts = url.split("/")
        if parts[-1].endswith("_candles_hour_1.bi5"):
            year, month0 = int(parts[-3]), int(parts[-2])
            side = parts[-1].split("_")[0]
            if date(year, month0 + 1, 1) in self.missing_months:
                return b""
            return make_hour_bi5(year, month0 + 1, side, self.scale)
        year, month0, day_ = int(parts[-4]), int(parts[-3]), int(parts[-2])
        side = parts[-1].split("_")[0]
        d = date(year, month0 + 1, day_)
        if d in self.missing:
            return b""
        return make_bi5(d, side, self.scale)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_root=tmp_path / "data",
        holdout=HoldoutSettings(
            cutoff=datetime(2024, 7, 1, tzinfo=UTC),
            access_log=tmp_path / "data" / "holdout_access.jsonl",
            reserved_instruments=frozenset({"GBPUSD"}),
        ),
    )
