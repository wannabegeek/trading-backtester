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


class FakeDownloader:
    """Serves synthetic files and counts calls; can mark days as missing (404)."""

    def __init__(self, scale: float = 1e5, missing: set[date] | None = None):
        self.calls: list[str] = []
        self.scale = scale
        self.missing = missing or set()

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        parts = url.split("/")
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
