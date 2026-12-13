"""The one supported way for research code to load bars."""

from __future__ import annotations

from datetime import UTC, datetime

import polars as pl

from backtester.config import Settings, load_settings
from backtester.data.holdout import HoldoutGuard
from backtester.data.schema import Timeframe, with_mid
from backtester.data.store import BarStore


def _utc(dt: datetime | str | None) -> datetime | None:
    if dt is None:
        return None
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"datetimes must be timezone-aware (got {dt!r})")
    return dt.astimezone(UTC)


def load_bars(
    instrument: str,
    timeframe: Timeframe | str,
    start: datetime | str | None = None,
    end: datetime | str | None = None,
    *,
    source: str = "dukascopy",
    holdout: bool = False,
    reason: str | None = None,
    mid: bool = True,
    settings: Settings | None = None,
) -> pl.DataFrame:
    """Load bars in [start, end), enforcing the locked reserve.

    Without ``holdout=True`` the request must end at or before the reserve
    cutoff; an open end is clipped to the cutoff. With ``holdout=True`` a
    ``reason`` is required and the access is logged.
    """
    settings = settings or load_settings()
    tf = Timeframe(timeframe)
    guard = HoldoutGuard(settings.holdout)
    start_utc, end_utc = guard.check(instrument, _utc(start), _utc(end), holdout, reason)
    df = BarStore(settings.data_root).read_unguarded(instrument, tf.value, source,
                                                     start_utc, end_utc)
    return with_mid(df) if mid else df
