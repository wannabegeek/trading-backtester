"""Daily coin prices from Binance's archive: dates, reused names, exclusions and the reserve."""

import io
import re
import zipfile
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qs, urlparse

import polars as pl
import pytest

from backtester.config import HoldoutSettings, Settings
from backtester.data import coins

CUTOFF = datetime(2025, 7, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(coins, "RETRY_WAIT", 0)


@pytest.fixture
def settings(tmp_path):
    root = tmp_path / "data"
    return Settings(root, HoldoutSettings(CUTOFF, root / "log.jsonl", frozenset()))


def days(first, last):
    return [first + timedelta(i) for i in range((last - first).days + 1)]


def row(day, price=10.0, volume=5.0, unit=1000, **change):
    t = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()) * unit
    r = dict(t=t, open=price, high=price * 1.1, low=price * 0.9, close=price, volume=1,
             end=t + 1, dollars=volume, n=3, a=0, b=0, c=0) | change
    return ",".join(str(v) for v in r.values())


def packed(rows):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("x.csv", "\n".join(rows) + "\n")
    return out.getvalue()


def archive(files, page=1000):
    """A fake archive. ``files``: {(symbol, "YYYY-MM"): rows}. Records every address."""
    keys = sorted(f"{coins.ROOT}{s}/1d/{s}-1d-{m}.zip" for s, m in files)

    def get(url):
        get.urls.append(url)
        got = re.search(r"/([A-Z0-9]+)-1d-(\d{4}-\d\d)\.zip$", url)
        if got:
            return packed(files[got[1], got[2]])
        q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
        after = q.get("marker", "")
        if q["prefix"] == coins.ROOT:
            all_ = sorted({f"{coins.ROOT}{s}/" for s, _ in files})
            tag = "<CommonPrefixes><Prefix>{}</Prefix></CommonPrefixes>"
        else:
            all_ = [k for k in keys if k.startswith(q["prefix"])]
            tag = "<Contents><Key>{}</Key></Contents>"
        left = [k for k in all_ if k > after]
        more = len(left) > page
        text = "".join(tag.format(k) for k in left[:page])
        text += f"<IsTruncated>{str(more).lower()}</IsTruncated>"
        if more:
            text += f"<NextMarker>{left[page - 1]}</NextMarker>"
        return text.encode()

    get.urls = []
    return get


def month(m, **kw):
    y, n = map(int, m.split("-"))
    last = (date(y + n // 12, n % 12 + 1, 1)) - timedelta(1)
    return [row(d, **kw) for d in days(date(y, n, 1), last)]


def load(settings, files, **kw):
    coins.download(settings, archive(files, **kw))
    return coins.load_coins(settings)


def test_both_date_formats(settings):
    df = load(settings, {("BTCUSDT", "2024-12"): month("2024-12"),
                         ("BTCUSDT", "2025-01"): month("2025-01", unit=1_000_000)})
    assert df["date"].to_list() == days(date(2024, 12, 1), date(2025, 1, 31))
    assert df["volume"].to_list() == [5.0] * 62  # dollars, not coins


def test_heading_row_skipped(settings):
    df = load(settings, {("BTCUSDT", "2024-12"): ["open_time,open,high", *month("2024-12")]})
    assert len(df) == 31


def test_wrong_month_refused(settings):
    with pytest.raises(ValueError, match="month"):
        load(settings, {("BTCUSDT", "2024-12"): month("2024-11")})


def test_never_asks_past_cutoff(settings):
    get = archive({("BTCUSDT", m): month(m) for m in ("2025-05", "2025-06", "2025-07", "2026-01")})
    coins.download(settings, get)
    asked = [u[-11:-4] for u in get.urls if u.endswith(".zip")]
    assert sorted(asked) == ["2025-05", "2025-06"]


def test_reserved_rows_dropped(settings):
    load(settings, {("BTCUSDT", "2025-06"): month("2025-06")})
    path = settings.data_root / "crypto" / "coins.parquet"
    saved = pl.read_parquet(path)
    late = saved.tail(1).with_columns(date=pl.lit(date(2025, 7, 1)))
    pl.concat([saved, late]).write_parquet(path)
    assert coins.load_coins(settings)["date"].max() == date(2025, 6, 30)


def test_reused_name_splits(settings):
    old = [row(d) for d in days(date(2022, 5, 1), date(2022, 5, 13))]
    new = [row(d, price=9000.0) for d in days(date(2022, 5, 31), date(2022, 5, 31))]
    df = load(settings, {("LUNAUSDT", "2022-05"): old + new})
    first, second = df.filter(coin="LUNA"), df.filter(coin="LUNA#2")
    assert (len(first), len(second), len(df)) == (13, 1, 14)
    assert second["close"].to_list() == [9000.0]


@pytest.mark.parametrize("skipped, names", [(2, ["BTC"]), (3, ["BTC", "BTC#2"])])
def test_gap_of_three_days_splits(settings, skipped, names):
    rows = [row(date(2024, 1, 1)), row(date(2024, 1, 2 + skipped))]
    df = load(settings, {("BTCUSDT", "2024-01"): rows})
    assert sorted(df["coin"].unique()) == names


def test_days_without_trades_dropped(settings):
    rows = [row(date(2024, 1, 1)), row(date(2024, 1, 2), volume=0.0), row(date(2024, 1, 3))]
    df = load(settings, {("BTCUSDT", "2024-01"): rows})
    assert df["date"].to_list() == [date(2024, 1, 1), date(2024, 1, 3)]


def test_excluded_never_loaded(settings):
    names = ["USDC", "UST", "EUR", "PAXG", "WBTC", "BETH", "BTCUP", "ETHDOWN", "BEAR", "BNBBULL",
             "BTC"]
    get = archive({(f"{n}USDT", "2024-01"): month("2024-01") for n in names})
    assert coins.download(settings, get) == ["BTC"]
    assert coins.load_coins(settings)["coin"].unique().to_list() == ["BTC"]
    assert not any("USDCUSDT" in u for u in get.urls)


def test_only_dollar_pairs(settings):
    get = archive({(s, "2024-01"): month("2024-01") for s in ("ETHUSDT", "ETHBTC", "BTCUSDC")})
    assert coins.download(settings, get) == ["ETH"]


def test_jup_and_syrup_kept(settings):
    get = archive({(s, "2024-01"): month("2024-01") for s in ("JUPUSDT", "SYRUPUSDT")})
    assert coins.download(settings, get) == ["JUP", "SYRUP"]


@pytest.mark.parametrize("change", [{"low": 0}, {"high": 1}, {"close": "nan"}, {"dollars": -1}])
def test_bad_prices_refused(settings, change):
    rows = month("2024-01")
    rows[3] = row(date(2024, 1, 4), **change)
    with pytest.raises(ValueError, match="bad prices for BTC"):
        load(settings, {("BTCUSDT", "2024-01"): rows})


def test_repeated_day_refused(settings):
    with pytest.raises(ValueError, match="repeated"):
        load(settings, {("BTCUSDT", "2024-01"): [*month("2024-01"), row(date(2024, 1, 4))]})


def test_missing_month_reported(settings):
    df = load(settings, {("BTCUSDT", m): month(m) for m in ("2024-01", "2024-03")})
    assert coins.gaps(df).select("coin", "from", "to", "days").rows() == [
        ("BTC", date(2024, 1, 31), date(2024, 3, 1), 29)]


def test_failed_download_keeps_old_file(settings):
    load(settings, {("BTCUSDT", "2024-01"): month("2024-01")})
    good = archive({("BTCUSDT", m): month(m) for m in ("2024-01", "2024-02")})

    def get(url):
        if url.endswith("2024-02.zip"):
            raise OSError("no answer")
        return good(url)

    with pytest.raises(OSError):
        coins.download(settings, get)
    assert len(coins.load_coins(settings)) == 31


def test_retries_then_resumes_from_saved_files(settings):
    good, failed = archive({("BTCUSDT", "2024-01"): month("2024-01")}), []

    def get(url):
        if not failed:
            failed.append(url)
            raise OSError("no answer")
        return good(url)

    coins.download(settings, get)
    before = len([u for u in good.urls if u.endswith(".zip")])
    coins.download(settings, get)
    assert before == len([u for u in good.urls if u.endswith(".zip")]) == 1


def test_long_lists_paged(settings):
    names = [f"C{i}" for i in range(7)]
    get = archive({(f"{n}USDT", "2024-01"): month("2024-01") for n in names}, page=3)
    assert coins.download(settings, get) == names


def test_jumps_found(settings):
    prices = [10.0, 11.0, 40.0, 41.0, 9.0]
    rows = [row(date(2024, 1, 1 + i), price=p) for i, p in enumerate(prices)]
    df = load(settings, {("BTCUSDT", "2024-01"): rows})
    assert coins.jumps(df)["date"].to_list() == [date(2024, 1, 3), date(2024, 1, 5)]
