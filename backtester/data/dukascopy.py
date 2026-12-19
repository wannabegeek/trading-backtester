"""Fetch historical FX candles from Dukascopy's free datafeed.

Dukascopy publishes one LZMA-compressed ``.bi5`` file per instrument, day and
price side, holding that day's 1-minute candles:

    https://datafeed.dukascopy.com/datafeed/EURUSD/2024/00/02/BID_candles_min_1.bi5

Note the month is zero-based (January = 00). Each record is 24 bytes,
big-endian: seconds since 00:00 UTC (uint32), open, close, low, high (uint32,
price multiplied by the instrument's point scale) and volume (float32).

Dukascopy also publishes one file per instrument, month and side holding
that month's hourly candles (same record format, times counted from the
start of the month):

    https://datafeed.dukascopy.com/datafeed/EURUSD/2024/00/BID_candles_hour_1.bi5

For complete months we use those: two requests per month instead of ~60,
which matters because the free feed blocks an IP for hours after a few dozen
requests. For the current, incomplete month (or a month whose hourly file is
missing) we fall back to the daily minute files and aggregate them to hours.
Either way, hours with no trading are dropped. Raw files are cached on disk
so a re-run never downloads the same file twice.
"""

from __future__ import annotations

import email.utils
import lzma
import random
import struct
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl

from backtester.data.schema import BAR_SCHEMA, Timeframe, empty_bars

SOURCE = "dukascopy"
BASE_URL = "https://datafeed.dukascopy.com/datafeed"
RECORD = struct.Struct(">5If")  # time, open, close, low, high, volume

# Instruments quoted to 3 decimal places (scale 1e3); everything else in
# this table is quoted to 5 (scale 1e5). Extend as instruments are added.
_THREE_DP = {"USDJPY", "EURJPY", "GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY", "XAUUSD"}
SUPPORTED = {
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD",
    "EURGBP", "EURJPY", "GBPJPY", "EURCHF", "AUDJPY", "XAUUSD",
}

Downloader = Callable[[str], bytes]


def point_scale(instrument: str) -> float:
    instrument = instrument.upper()
    if instrument not in SUPPORTED:
        raise ValueError(f"{instrument} is not in the supported instrument table")
    return 1e3 if instrument in _THREE_DP else 1e5


def day_url(instrument: str, day: date, side: str) -> str:
    side = side.upper()
    if side not in ("BID", "ASK"):
        raise ValueError("side must be BID or ASK")
    return (f"{BASE_URL}/{instrument.upper()}/{day.year:04d}/{day.month - 1:02d}/"
            f"{day.day:02d}/{side}_candles_min_1.bi5")


def month_url(instrument: str, year: int, month: int, side: str) -> str:
    side = side.upper()
    if side not in ("BID", "ASK"):
        raise ValueError("side must be BID or ASK")
    return f"{BASE_URL}/{instrument.upper()}/{year:04d}/{month - 1:02d}/{side}_candles_hour_1.bi5"


def decode_candles(payload: bytes, day: date, scale: float) -> pl.DataFrame:
    """Decode a .bi5 candle file into a DataFrame (UTC timestamps).

    ``day`` is the date the file's time offsets count from: the day itself
    for a minute file, the first of the month for a monthly hourly file.
    """
    if not payload:
        return pl.DataFrame(schema={"timestamp": pl.Datetime("us", "UTC"), "open": pl.Float64,
                                    "high": pl.Float64, "low": pl.Float64,
                                    "close": pl.Float64, "volume": pl.Float64})
    raw = lzma.decompress(payload)
    if len(raw) % RECORD.size:
        raise ValueError(f"corrupt candle file for {day}: {len(raw)} bytes")
    midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
    rows = [RECORD.unpack_from(raw, i) for i in range(0, len(raw), RECORD.size)]
    return pl.DataFrame(
        {
            "timestamp": [midnight + timedelta(seconds=r[0]) for r in rows],
            "open": [r[1] / scale for r in rows],
            "close": [r[2] / scale for r in rows],
            "low": [r[3] / scale for r in rows],
            "high": [r[4] / scale for r in rows],
            "volume": [float(r[5]) for r in rows],
        },
        schema={"timestamp": pl.Datetime("us", "UTC"), "open": pl.Float64, "close": pl.Float64,
                "low": pl.Float64, "high": pl.Float64, "volume": pl.Float64},
    )


# Status codes that mean "slow down / try again later" rather than "no".
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _retry_after(err: urllib.error.HTTPError) -> float | None:
    """Seconds the server asked us to wait, if it sent a usable Retry-After."""
    value = err.headers.get("Retry-After") if err.headers else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def http_download(
    url: str,
    retries: int = 8,
    pause: float = 2.0,
    max_wait: float = 60.0,
    *,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
) -> bytes:
    """Download a URL. A missing file (404) is returned as empty: no data that day.

    Dukascopy throttles sustained downloading with 429/503 responses, so those
    (and other transient server or network errors) are retried with capped
    exponential backoff, honouring Retry-After when the server sends one.
    Other HTTP errors (403, 400, ...) are raised immediately.
    """
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "backtester/0.1"})
            with opener(req, timeout=30) as resp:
                data = resp.read()
            if pause:
                sleep(pause)  # be polite to a free service
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            if e.code not in RETRYABLE_STATUS or attempt == retries - 1:
                raise
            wait = _retry_after(e)
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries - 1:
                raise
            wait = None
        if wait is None:
            wait = 2.0 ** attempt + jitter()
        sleep(min(wait, max_wait))
    raise RuntimeError("unreachable")


def _utc_today() -> date:
    return datetime.now(UTC).date()


def _next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


class DukascopyClient:
    def __init__(self, cache_dir: Path, downloader: Downloader = http_download,
                 today: Callable[[], date] = _utc_today):
        self.cache_dir = Path(cache_dir)
        self.download = downloader
        self.today = today

    def _raw(self, instrument: str, day: date, side: str) -> bytes:
        path = (self.cache_dir / instrument / f"{day:%Y}" / f"{day:%m}"
                / f"{day:%d}_{side}.bi5")
        if path.exists():
            return path.read_bytes()
        data = self.download(day_url(instrument, day, side))
        # Never cache today's partial file.
        if day < self.today():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

    def _raw_month(self, instrument: str, month: date, side: str) -> bytes:
        path = (self.cache_dir / instrument / f"{month:%Y}" / f"{month:%m}"
                / f"hour_{side}.bi5")
        if path.exists():
            return path.read_bytes()
        data = self.download(month_url(instrument, month.year, month.month, side))
        # Only called for complete months. An empty file may just mean
        # Dukascopy hasn't published the month yet, so don't cache that.
        if data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

    def _candles(self, sides: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Join bid and ask candles on timestamp and drop untraded periods."""
        renamed = [
            df.rename({c: f"{side.lower()}_{c}" for c in df.columns if c != "timestamp"})
            for side, df in sides.items()
        ]
        joined = renamed[0].join(renamed[1], on="timestamp", how="inner")
        # Dukascopy writes flat zero-volume candles when nothing traded
        # (weekends, holidays). Drop them.
        return joined.filter((pl.col("bid_volume") > 0) | (pl.col("ask_volume") > 0))

    def minute_candles(self, instrument: str, day: date) -> pl.DataFrame:
        """Bid and ask minute candles for one day, joined on timestamp."""
        instrument = instrument.upper()
        scale = point_scale(instrument)
        return self._candles({
            side: decode_candles(self._raw(instrument, day, side), day, scale)
            for side in ("BID", "ASK")
        })

    def hour_candles(self, instrument: str, month: date) -> pl.DataFrame | None:
        """Bid and ask hourly candles for one complete month, or None if
        Dukascopy has no hourly file for it."""
        instrument = instrument.upper()
        scale = point_scale(instrument)
        month = month.replace(day=1)
        raw = {side: self._raw_month(instrument, month, side) for side in ("BID", "ASK")}
        if not all(raw.values()):
            return None
        return self._candles({
            side: decode_candles(data, month, scale) for side, data in raw.items()
        })

    def hourly_bars(self, instrument: str, start: date, end: date) -> pl.DataFrame:
        """Hourly bid/ask bars for every day in [start, end)."""
        instrument = instrument.upper()
        frames = []
        month = start.replace(day=1)
        while month < end:
            lo, hi = max(month, start), min(_next_month(month), end)
            hours = None
            if _next_month(month) <= self.today():  # month is complete
                hours = self.hour_candles(instrument, month)
            if hours is not None:
                frames.append(hours.filter(
                    (pl.col("timestamp") >= datetime(lo.year, lo.month, lo.day, tzinfo=UTC))
                    & (pl.col("timestamp") < datetime(hi.year, hi.month, hi.day, tzinfo=UTC))
                ))
            else:
                day = lo
                while day < hi:
                    frames.append(self.minute_candles(instrument, day))
                    day += timedelta(days=1)
            month = _next_month(month)
        candles = pl.concat(frames) if frames else pl.DataFrame()
        if candles.is_empty():
            return empty_bars()
        return candles_to_hourly(candles, instrument)


def candles_to_hourly(candles: pl.DataFrame, instrument: str) -> pl.DataFrame:
    """Aggregate minute (or already-hourly) bid/ask candles to hourly bars."""
    bars = (
        candles.sort("timestamp")
        .group_by_dynamic("timestamp", every="1h", label="left", closed="left")
        .agg(
            pl.col("bid_open").first(), pl.col("bid_high").max(),
            pl.col("bid_low").min(), pl.col("bid_close").last(),
            pl.col("ask_open").first(), pl.col("ask_high").max(),
            pl.col("ask_low").min(), pl.col("ask_close").last(),
            pl.col("bid_volume").sum().alias("volume"),
        )
        .with_columns(
            pl.lit(instrument).alias("instrument"),
            pl.lit(Timeframe.H1.value).alias("timeframe"),
            pl.lit(SOURCE).alias("source"),
        )
    )
    return bars.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA)
