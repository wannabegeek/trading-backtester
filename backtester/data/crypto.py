"""Hourly bitcoin and ether prices in US dollars, from Bitstamp.

    python -m backtester.data.crypto    # download, or refresh

Free, public and needs no account. Prices are trades, with no bid and ask. Hours
with no trades repeat the previous close and have zero volume, so they must never
be traded.

The locked reserve applies here too: nothing on or after the cutoff is requested,
saved or loaded.
"""

from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import torch

from backtester.config import Settings, load_settings
from backtester.data.holdout import HoldoutGuard
from backtester.engine.market import Market

MARKETS = {  # first hour of the first full day used
    "BTCUSD": datetime(2012, 1, 1, tzinfo=UTC),
    "ETHUSD": datetime(2017, 8, 17, tzinfo=UTC),
}
URL = "https://www.bitstamp.net/api/v2/ohlc/{}/?step=3600&limit={}&start={}&end={}"
COINBASE_URL = ("https://api.exchange.coinbase.com/products/BTC-USD/candles"
                "?granularity=86400&start={}&end={}")
COINBASE_START = date(2016, 1, 1)

HOUR = timedelta(hours=1)
PAGE, COINBASE_PAGE = 1000, 300
MAX_HOLE = timedelta(days=7)    # hours the source left out, in one stretch
MAX_EDGE = timedelta(hours=24)  # missing at either end
RETRIES, RETRY_WAIT, PAUSE = 3, 5, 0.3

BAR_HOURS = {"4h": 4, "1d": 24}
PRICES = ("open", "high", "low", "close")
SCHEMA = {"timestamp": pl.Datetime("us", "UTC"), **{k: pl.Float64 for k in (*PRICES, "volume")}}


def _get(url: str) -> bytes:
    # Coinbase refuses urllib's default client name.
    req = urllib.request.Request(url, headers={"User-Agent": "backtester/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _fetch(get: Callable[[str], bytes], url: str) -> object:
    for attempt in range(RETRIES + 1):
        try:
            return json.loads(get(url))
        except (OSError, http.client.HTTPException, json.JSONDecodeError):
            if attempt == RETRIES:
                raise
            time.sleep(RETRY_WAIT * (attempt + 1))


def _cutoff(market: str, settings: Settings) -> datetime:
    return HoldoutGuard(settings.holdout).check(market, None, None, False, None)[1]


def _path(market: str, settings: Settings) -> Path:
    return settings.data_root / "crypto" / f"{market}.parquet"


def _check(df: pl.DataFrame, market: str, first: datetime, cutoff: datetime) -> None:
    if df.is_empty():
        raise ValueError(f"incomplete download for {market}: no bars")
    ok = (pl.all_horizontal(pl.col(*PRICES, "volume").is_finite()) & (pl.col("low") > 0)
          & (pl.col("volume") >= 0)
          & (pl.col("high") >= pl.max_horizontal("open", "close", "low"))
          & (pl.col("low") <= pl.min_horizontal("open", "close")))
    bad = df.filter(~ok)
    if len(bad):
        raise ValueError(f"bad prices for {market} in {len(bad)} bars, first {bad['timestamp'][0]}")
    start, end = df["timestamp"][0], df["timestamp"][-1]
    hole = df["timestamp"].diff().max() or HOUR
    if start - first > MAX_EDGE or cutoff - HOUR - end > MAX_EDGE or hole > MAX_HOLE:
        raise ValueError(f"incomplete download for {market}: {start} to {end}, "
                         f"longest hole {hole}")


def _fill(df: pl.DataFrame, first: datetime, cutoff: datetime) -> pl.DataFrame:
    """One row for every hour. Hours the source left out get the previous close, no volume."""
    hours = pl.DataFrame({"timestamp": pl.datetime_range(
        first, cutoff - HOUR, "1h", time_unit="us", eager=True)})
    out = hours.join(df, on="timestamp", how="left").sort("timestamp")
    last = pl.col("close").forward_fill().fill_null(pl.col("open").drop_nulls().first())
    return out.with_columns(*(pl.col(k).fill_null(last) for k in PRICES),
                            pl.col("volume").fill_null(0.0))


def _holes(df: pl.DataFrame, first: datetime, cutoff: datetime) -> list[tuple[datetime, int]]:
    """(first hour, hours) for each stretch the source left out."""
    have = [first - HOUR, *df["timestamp"], cutoff]
    return [(a + HOUR, int((b - a) / HOUR) - 1) for a, b in pairwise(have) if b - a > HOUR]


def download(market: str, settings: Settings, get: Callable[[str], bytes] = _get
             ) -> list[tuple[datetime, int]]:
    """Fetch and save one market, or raise and leave any existing file alone.

    Returns each stretch of hours the source left out: (first hour, hours)."""
    first, cutoff = MARKETS[market], _cutoff(market, settings)
    rows, at = [], first
    while at < cutoff:
        n = min(PAGE, int((cutoff - at) / HOUR))
        url = URL.format(market.lower(), n, int(at.timestamp()),
                         int((at + (n - 1) * HOUR).timestamp()))
        rows += [(datetime.fromtimestamp(int(r["timestamp"]), UTC),
                  *(float(r[k]) for k in (*PRICES, "volume")))
                 for r in _fetch(get, url)["data"]["ohlc"]]
        at += n * HOUR
        time.sleep(PAUSE)
    df = (pl.DataFrame(rows, schema=SCHEMA, orient="row")
          .filter((pl.col("timestamp") >= first) & (pl.col("timestamp") < cutoff))
          .unique("timestamp").sort("timestamp"))
    _check(df, market, first, cutoff)
    out = _fill(df, first, cutoff)
    path = _path(market, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    return _holes(df, first, cutoff)


def load_crypto(market: str, settings: Settings | None = None) -> pl.DataFrame:
    """One row per hour: timestamp (UTC, start of the hour), prices and volume."""
    settings = settings or load_settings()
    cutoff = _cutoff(market, settings)
    return pl.read_parquet(_path(market, settings)).filter(pl.col("timestamp") < cutoff)


def daily_closes(bars: pl.DataFrame) -> pl.DataFrame:
    """(date, close): the last real trade before each midnight UTC."""
    real = pl.col("close").filter(pl.col("volume") > 0).last()
    return (bars.sort("timestamp").group_by(date=pl.col("timestamp").dt.date())
            .agg(close=real, raw=pl.col("close").last()).sort("date")
            .select("date", pl.col("close").forward_fill().fill_null(pl.col("raw"))))


def crypto_market(bars: pl.DataFrame, instrument: str, timeframe: str) -> Market:
    """4-hour or daily bars from midnight UTC, for the engine.

    Built only from hours with trades, so a bar opens at its first real trade and a
    bar with none is left out. The last row isn't a real bar: every price is the
    final close, so that a position held through the last real bar can be valued.
    """
    if timeframe not in BAR_HOURS:
        raise ValueError(f"no {timeframe} bars, only {', '.join(BAR_HOURS)}")
    b = (bars.filter(pl.col("volume") > 0).sort("timestamp")
         .group_by_dynamic("timestamp", every=timeframe)
         .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
              pl.col("close").last()))
    if b.is_empty():
        raise ValueError("no bars")
    times = b["timestamp"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    end, last = times[-1] + np.timedelta64(BAR_HOURS[timeframe], "h"), b["close"][-1]
    prices = [torch.tensor([*b[k], last], dtype=torch.float64) for k in PRICES]
    return Market(instrument, timeframe, np.append(times, end), *prices,
                  torch.zeros(len(b) + 1, dtype=torch.float64))


def coinbase_closes(settings: Settings, get: Callable[[str], bytes] = _get) -> pl.DataFrame:
    """Coinbase's daily bitcoin closes, only to check ours against."""
    end = _cutoff("BTCUSD", settings).date()
    rows, at = [], COINBASE_START
    while at < end:
        last = min(at + timedelta(COINBASE_PAGE - 1), end - timedelta(1))
        got = _fetch(get, COINBASE_URL.format(f"{at}T00:00:00Z", f"{last}T00:00:00Z"))
        rows += [(datetime.fromtimestamp(r[0], UTC).date(), float(r[4])) for r in got]
        at = last + timedelta(1)
        time.sleep(PAUSE)
    return (pl.DataFrame(rows, schema={"date": pl.Date, "close": pl.Float64}, orient="row")
            .filter((pl.col("date") >= COINBASE_START) & (pl.col("date") < end))
            .unique("date").sort("date"))


def compare_closes(ours: pl.DataFrame, other: pl.DataFrame) -> pl.DataFrame:
    """Days both have: date, ours, other and the difference in percent."""
    return (ours.rename({"close": "ours"}).join(other.rename({"close": "other"}), on="date")
            .sort("date")
            .with_columns(diff_pct=(pl.col("ours") / pl.col("other") - 1) * 100))


def main() -> int:
    """Download, then print coverage and the Coinbase check. Prints no returns."""
    settings = load_settings()
    for market in MARKETS:
        left_out = download(market, settings)
        df = load_crypto(market, settings)
        traded = df.filter(pl.col("volume") > 0)["timestamp"]
        gaps = pl.DataFrame({"from": traded, "gap": traded.diff().shift(-1)}).drop_nulls()
        print(f"{market}: {df['timestamp'][0]} to {df['timestamp'][-1]}, {len(df)} hours, "
              f"{sum(n for _, n in left_out)} left out by the source")
        for t, n in sorted(left_out, key=lambda x: -x[1])[:10]:
            print(f"    left out: {n} hours from {t:%Y-%m-%d %H:%M}")
        print("  empty hours by year:", dict(
            df.group_by(y=pl.col("timestamp").dt.year())
            .agg((pl.col("volume") == 0).sum()).sort("y").iter_rows()))
        print("  longest stretches without a trade:",
              *(f"{t:%Y-%m-%d %H:%M} {g}" for t, g in gaps.top_k(5, by="gap").iter_rows()),
              sep="\n    ")
    diff = compare_closes(daily_closes(load_crypto("BTCUSD", settings)),
                          coinbase_closes(settings))
    size = diff["diff_pct"].abs()
    print(f"against Coinbase: {len(diff)} days, median {size.median():.3f}%, "
          f"over 1%: {(size > 1).sum()}, over 3%: {(size > 3).sum()}")
    print(diff.with_columns(size=size).top_k(10, by="size").drop("size"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
