import json
from datetime import UTC, date, datetime

import polars as pl
import pytest

from backtester.data import HoldoutAccessError, load_bars
from backtester.data.dukascopy import DukascopyClient
from backtester.data.fetch import fetch
from backtester.data.quality import check_bars
from backtester.data.store import BarStore
from tests.conftest import FakeDownloader

CUTOFF = datetime(2024, 7, 1, tzinfo=UTC)


@pytest.fixture
def populated(settings, tmp_path):
    """EURUSD and GBPUSD from late June to early July 2024, straddling the cutoff."""
    client = DukascopyClient(tmp_path / "raw", FakeDownloader())
    store = BarStore(settings.data_root)
    for inst in ("EURUSD", "GBPUSD"):
        fetch(inst, date(2024, 6, 24), date(2024, 7, 6), client, store, log=lambda *_: None)
    return settings


# ---- store ------------------------------------------------------------------

def test_store_upsert_is_idempotent(settings, tmp_path):
    client = DukascopyClient(tmp_path / "raw", FakeDownloader())
    bars = client.hourly_bars("EURUSD", date(2024, 1, 8), date(2024, 1, 10))
    store = BarStore(settings.data_root)
    store.write(bars)
    store.write(bars)
    back = store.read_unguarded("EURUSD", "1h", "dukascopy")
    assert back.height == bars.height
    assert back["timestamp"].is_sorted()


def test_store_upsert_replaces_rows(settings, tmp_path):
    client = DukascopyClient(tmp_path / "raw", FakeDownloader())
    bars = client.hourly_bars("EURUSD", date(2024, 1, 8), date(2024, 1, 9))
    store = BarStore(settings.data_root)
    store.write(bars)
    store.write(bars.head(1).with_columns(pl.lit(9.99).alias("bid_close")))
    back = store.read_unguarded("EURUSD", "1h", "dukascopy")
    assert back.height == bars.height
    assert back["bid_close"][0] == 9.99


def test_store_spans_year_boundary(settings, tmp_path):
    client = DukascopyClient(tmp_path / "raw", FakeDownloader())
    store = BarStore(settings.data_root)
    store.write(client.hourly_bars("EURUSD", date(2024, 12, 30), date(2025, 1, 3)))
    back = store.read_unguarded("EURUSD", "1h", "dukascopy",
                                datetime(2024, 12, 31, tzinfo=UTC),
                                datetime(2025, 1, 2, tzinfo=UTC))
    assert back["timestamp"].min() == datetime(2024, 12, 31, tzinfo=UTC)
    assert back["timestamp"].max() == datetime(2025, 1, 1, 23, tzinfo=UTC)


# ---- holdout guard ----------------------------------------------------------

def test_open_end_is_clipped_to_cutoff(populated):
    df = load_bars("EURUSD", "1h", settings=populated)
    assert not df.is_empty()
    assert df["timestamp"].max() < CUTOFF
    assert {"open", "high", "low", "close", "spread"} <= set(df.columns)


def test_end_after_cutoff_is_refused(populated):
    with pytest.raises(HoldoutAccessError, match="after the reserve cutoff"):
        load_bars("EURUSD", "1h", end="2024-07-03T00:00:00Z", settings=populated)


def test_start_inside_reserve_is_refused(populated):
    with pytest.raises(HoldoutAccessError, match="inside the locked reserve"):
        load_bars("EURUSD", "1d", start="2024-07-02T00:00:00Z", settings=populated)


def test_end_exactly_at_cutoff_is_allowed(populated):
    df = load_bars("EURUSD", "1h", end=CUTOFF, settings=populated)
    assert df["timestamp"].max() < CUTOFF


def test_reserved_instrument_is_refused(populated):
    with pytest.raises(HoldoutAccessError, match="reserved instrument"):
        load_bars("GBPUSD", "1h", end="2024-06-28T00:00:00Z", settings=populated)


def test_holdout_needs_a_reason(populated):
    with pytest.raises(HoldoutAccessError, match="reason"):
        load_bars("EURUSD", "1h", holdout=True, settings=populated)
    with pytest.raises(HoldoutAccessError, match="reason"):
        load_bars("EURUSD", "1h", holdout=True, reason="   ", settings=populated)
    assert not populated.holdout.access_log.exists()


def test_holdout_access_returns_reserve_and_is_logged(populated):
    df = load_bars("EURUSD", "1h", start=CUTOFF, holdout=True,
                   reason="final test of ema-crossover v1", settings=populated)
    assert df["timestamp"].min() >= CUTOFF
    load_bars("GBPUSD", "1d", holdout=True, reason="instrument check", settings=populated)
    log = [json.loads(line) for line in populated.holdout.access_log.read_text().splitlines()]
    assert [e["instrument"] for e in log] == ["EURUSD", "GBPUSD"]
    assert log[0]["reason"] == "final test of ema-crossover v1"
    assert log[0]["start"] == CUTOFF.isoformat()
    assert {"at", "user", "commit", "end"} <= set(log[0])


def test_naive_datetimes_rejected(populated):
    with pytest.raises(ValueError, match="timezone"):
        load_bars("EURUSD", "1h", start=datetime(2024, 6, 25), settings=populated)


# ---- fetch end to end -------------------------------------------------------

def test_fetch_builds_all_timeframes_with_clean_quality(populated):
    store = BarStore(populated.data_root)
    for tf in ("1h", "4h", "1d"):
        bars = store.read_unguarded("EURUSD", tf, "dukascopy")
        assert not bars.is_empty()
        report = check_bars(bars)
        assert report.ok, report
    daily = store.read_unguarded("EURUSD", "1d", "dukascopy")
    assert all(t.weekday() != 5 for t in daily["timestamp"])


def test_quality_flags_problems():
    ts = [datetime(2024, 1, 8, h, tzinfo=UTC) for h in (0, 1, 1, 0)]
    df = pl.DataFrame({
        "instrument": ["EURUSD"] * 4, "timeframe": ["1h"] * 4, "timestamp": ts,
        "bid_open": [1.0] * 4, "bid_high": [1.1, 1.1, 1.1, 0.9], "bid_low": [0.9] * 4,
        "bid_close": [1.0] * 4, "ask_open": [1.0] * 4, "ask_high": [1.1] * 4,
        "ask_low": [0.9] * 4, "ask_close": [1.0, 1.0, 1.0, 0.95], "volume": [1.0] * 4,
        "source": ["test"] * 4,
    })
    report = check_bars(df)
    assert report.duplicates == 2
    assert report.out_of_order == 1
    assert report.bad_ohlc == 1
    assert report.crossed_quotes == 1
    assert not report.ok
