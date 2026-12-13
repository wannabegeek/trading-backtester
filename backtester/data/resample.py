"""Build 4-hour and daily bars from hourly bars.

FX convention: the trading day ends at 17:00 New York time (22:00 UTC in
winter, 21:00 UTC in summer). Daily bars run 17:00 to 17:00 New York, and
4-hour bars are anchored to the same close (17:00, 21:00, 01:00, 05:00,
09:00, 13:00 New York), so 4-hour bars nest exactly inside daily bars and
the weekend never creates a stray Sunday daily bar.

Each bar's timestamp is its open time, converted back to UTC.
"""

from __future__ import annotations

import polars as pl

from backtester.data.schema import BAR_SCHEMA, Timeframe

NY = "America/New_York"
# Shift so that 17:00 New York becomes midnight of the next trading day.
_SESSION_SHIFT = "7h"

_EVERY = {Timeframe.H4: "4h", Timeframe.D1: "1d"}


def resample(hourly: pl.DataFrame, timeframe: Timeframe) -> pl.DataFrame:
    if timeframe == Timeframe.H1:
        return hourly
    if timeframe not in _EVERY:
        raise ValueError(f"cannot resample to {timeframe}")
    if hourly.is_empty():
        return hourly.with_columns(pl.lit(timeframe.value).alias("timeframe"))
    if hourly["timeframe"].unique().to_list() != [Timeframe.H1.value]:
        raise ValueError("resample expects hourly bars")

    groups = []
    for (instrument, source), df in hourly.group_by(["instrument", "source"]):
        session = (
            df.sort("timestamp")
            .with_columns(
                # New York wall-clock time, shifted so sessions start at 00:00,
                # as a naive datetime so DST changes don't distort buckets.
                pl.col("timestamp").dt.convert_time_zone(NY).dt.replace_time_zone(None)
                .dt.offset_by(_SESSION_SHIFT).alias("_session_time")
            )
            .group_by_dynamic("_session_time", every=_EVERY[timeframe],
                              label="left", closed="left")
            .agg(
                pl.col("timestamp").first().alias("_first_ts"),
                pl.col("bid_open").first(), pl.col("bid_high").max(),
                pl.col("bid_low").min(), pl.col("bid_close").last(),
                pl.col("ask_open").first(), pl.col("ask_high").max(),
                pl.col("ask_low").min(), pl.col("ask_close").last(),
                pl.col("volume").sum(),
            )
        )
        session = session.with_columns(
            # Bar open time: bucket start, shifted back to New York, then to UTC.
            pl.col("_session_time").dt.offset_by(f"-{_SESSION_SHIFT}")
            .dt.replace_time_zone(NY, ambiguous="earliest", non_existent="null")
            .dt.convert_time_zone("UTC").dt.cast_time_unit("us")
            .fill_null(pl.col("_first_ts")).alias("timestamp"),
            pl.lit(instrument).alias("instrument"),
            pl.lit(timeframe.value).alias("timeframe"),
            pl.lit(source).alias("source"),
        )
        groups.append(session.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA))
    return pl.concat(groups).sort(["instrument", "timestamp"])
