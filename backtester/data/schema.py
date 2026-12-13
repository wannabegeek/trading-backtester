"""The bar schema shared by every part of the data layer."""

from __future__ import annotations

from enum import StrEnum

import polars as pl


class Timeframe(StrEnum):
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"


PRICE_COLUMNS = [
    "bid_open", "bid_high", "bid_low", "bid_close",
    "ask_open", "ask_high", "ask_low", "ask_close",
]

# One row per bar. `timestamp` is the bar's open time in UTC.
BAR_SCHEMA: dict[str, pl.DataType] = {
    "instrument": pl.String,
    "timeframe": pl.String,
    "timestamp": pl.Datetime("us", "UTC"),
    **{c: pl.Float64 for c in PRICE_COLUMNS},
    "volume": pl.Float64,
    "source": pl.String,
}


def empty_bars() -> pl.DataFrame:
    return pl.DataFrame(schema=BAR_SCHEMA)


def with_mid(df: pl.DataFrame) -> pl.DataFrame:
    """Add mid-price OHLC and the closing spread."""
    return df.with_columns(
        *[((pl.col(f"bid_{k}") + pl.col(f"ask_{k}")) / 2).alias(k)
          for k in ("open", "high", "low", "close")],
        (pl.col("ask_close") - pl.col("bid_close")).alias("spread"),
    )
