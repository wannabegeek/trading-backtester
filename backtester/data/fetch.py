"""Command line: download Dukascopy data and build 1h, 4h and daily bars.

    python -m backtester.data.fetch EURUSD --start 2010-01-01
    python -m backtester.data.fetch EURUSD GBPUSD --start 2015-01-01 --end 2026-12-01

Downloads month by month, so an interrupted run loses at most one month,
and cached raw files mean a re-run skips what's already downloaded.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, date, datetime

from backtester.config import load_settings
from backtester.data.dukascopy import SOURCE, DukascopyClient
from backtester.data.quality import check_bars
from backtester.data.resample import resample
from backtester.data.schema import Timeframe
from backtester.data.store import BarStore


def _months(start: date, end: date):
    cur = date(start.year, start.month, 1)
    while cur < end:
        nxt = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
        yield max(cur, start), min(nxt, end)
        cur = nxt


def fetch(instrument: str, start: date, end: date, client: DukascopyClient,
          store: BarStore, log=print) -> None:
    instrument = instrument.upper()
    for m_start, m_end in _months(start, end):
        hourly = client.hourly_bars(instrument, m_start, m_end)
        store.write(hourly)
        log(f"{instrument} {m_start:%Y-%m}: {hourly.height} hourly bars")
    rebuild_higher_timeframes(instrument, store, log)


def rebuild_higher_timeframes(instrument: str, store: BarStore, log=print) -> None:
    hourly = store.read_unguarded(instrument, Timeframe.H1.value, SOURCE)
    for tf in (Timeframe.H4, Timeframe.D1):
        bars = resample(hourly, tf)
        store.write(bars)
        log(f"{instrument} {tf.value}: {bars.height} bars")
    for tf in Timeframe:
        report = check_bars(store.read_unguarded(instrument, tf.value, SOURCE))
        status = "ok" if report.ok else "PROBLEMS"
        log(f"{instrument} {tf.value} quality {status}: {report.rows} rows, "
            f"{report.duplicates} duplicates, {report.out_of_order} out of order, "
            f"{report.bad_ohlc} bad OHLC, {report.crossed_quotes} crossed quotes, "
            f"{len(report.gaps)} gaps")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("instruments", nargs="+")
    p.add_argument("--start", type=date.fromisoformat, required=True)
    p.add_argument("--end", type=date.fromisoformat,
                   default=datetime.now(UTC).date(), help="exclusive; default today")
    args = p.parse_args(argv)
    settings = load_settings()
    client = DukascopyClient(settings.data_root / "raw" / SOURCE)
    store = BarStore(settings.data_root)
    for instrument in args.instruments:
        fetch(instrument, args.start, args.end, client, store)
    return 0


if __name__ == "__main__":
    sys.exit(main())
