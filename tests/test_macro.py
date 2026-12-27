"""Exchange rates and policy rates for the currency ranking study."""

import io
import zipfile
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from backtester.config import HoldoutSettings, Settings
from backtester.data import macro

LAST = date(2025, 6, 30)


@pytest.fixture
def settings(tmp_path):
    """The project's real cutoff, with no reserved instruments."""
    root = tmp_path / "data"
    return Settings(root, HoldoutSettings(datetime(2025, 7, 1, tzinfo=UTC),
                                          root / "holdout_access.jsonl"))


def fred_csv(currency, rows):
    return f"observation_date,{macro.FRED[currency][0]}\n" + "".join(
        f"{d},{v}\n" for d, v in rows)


def bis_zip(rows, days, extra=()):
    """``rows``: (freq, area, values). A month column sits among the day columns."""
    head = ["FREQ", "Frequency", "REF_AREA", "Reference area", *extra, "2025-06",
            *map(str, days)]
    lines = [",".join(head)]
    for freq, area, values in rows:
        lines.append(",".join([freq, "x", area, "x", *extra, "99", *map(str, values)]))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("WS_CBPOL_csv_col.csv", "\n".join(lines))
    return buf.getvalue()


def source(last=date(2026, 3, 31), short=None, no_area=None):
    """A fake web: weekday prices and daily rates from December 1998 to ``last``."""
    n = (last - macro.START).days + 1
    days = [macro.START + timedelta(i) for i in range(n)]
    weekdays = [d for d in days if d.weekday() < 5 and d >= date(1999, 1, 4)]
    urls = []

    def get(url):
        urls.append(url)
        if url.endswith(".zip"):
            return bis_zip([("D", a, [2.5] * n) for a in macro.BIS_AREAS.values()
                            if a != no_area], days)
        cur = next(c for c, (s, _) in macro.FRED.items() if f"id={s}&" in url)
        stop = date(2025, 6, 10) if cur == short else last
        return fred_csv(cur, [(d, 1.25) for d in weekdays if d <= stop]).encode()

    get.urls = urls
    return get


def save(settings, fx, rates):
    folder = settings.data_root / "macro"
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(fx, schema=["date", "currency", "usd_value"], orient="row").write_parquet(
        folder / "fx.parquet")
    pl.DataFrame(rates, schema=["date", "currency", "rate"], orient="row").write_parquet(
        folder / "rates.parquet")


D0, D1, D2 = date(1999, 1, 4), date(1999, 1, 5), date(1999, 1, 6)


def fx_rows(days, currencies=macro.CURRENCIES[1:]):
    return [(d, c, 1.25) for d in days for c in currencies]


def test_quote_direction():
    assert macro.parse_fred(fred_csv("EUR", [(D0, 1.25)]), "EUR")["usd_value"][0] == 1.25
    assert macro.parse_fred(fred_csv("JPY", [(D0, 125)]), "JPY")["usd_value"][0] == 0.008


def test_blank_prices_dropped():
    df = macro.parse_fred(fred_csv("EUR", [(D0, ""), (D1, "."), (D2, 1.5)]), "EUR")
    assert df.rows() == [(D2, "EUR", 1.5)]


def test_web_page_refused():
    with pytest.raises(ValueError, match="DEXUSEU"):
        macro.parse_fred("<!DOCTYPE html>\n<html lang='en'>", "EUR")


def test_bis_reads_daily_rows_only():
    z = bis_zip([("M", "XM", [7, 7, 7]), ("D", "XM", [3.0, "", "NaN"]), ("D", "SE", [1, 1, 1]),
                 ("D", "US", [4.5, 4.75, 5])], [D0, D1, D2])
    assert sorted(macro.parse_bis(z).rows()) == [
        (D0, "EUR", 3.0), (D0, "USD", 4.5), (D1, "USD", 4.75), (D2, "USD", 5.0)]


def test_nothing_from_reserve_saved(settings):
    get = source()
    macro.download(settings, get)
    for name in ("fx", "rates"):
        df = pl.read_parquet(settings.data_root / "macro" / f"{name}.parquet")
        assert df["date"].max() == LAST
        assert df["currency"].n_unique() == (7 if name == "fx" else 8)
    fred = [u for u in get.urls if "fred" in u]
    assert len(fred) == 7 and all(u.endswith("&cosd=1998-12-01&coed=2025-06-30") for u in fred)
    assert not settings.holdout.access_log.exists()


def test_reserve_rows_in_files_not_returned(settings):
    days = [LAST, date(2025, 7, 1), date(2025, 7, 2)]
    save(settings, fx_rows(days), [(d, c, 1.0) for d in days for c in macro.CURRENCIES])
    values, rates = macro.load_macro(settings)
    assert values["date"].to_list() == [LAST] and rates["date"].to_list() == [LAST]


@pytest.mark.parametrize("fault, name", [({"short": "NZD"}, "NZD"), ({"no_area": "CA"}, "CAD")])
def test_short_download_keeps_old_files(settings, fault, name):
    macro.download(settings, source())
    files = [settings.data_root / "macro" / f"{n}.parquet" for n in ("fx", "rates")]
    before = [f.read_bytes() for f in files]
    with pytest.raises(ValueError, match=name):
        macro.download(settings, source(**fault))
    assert [f.read_bytes() for f in files] == before


def test_values_need_all_seven(settings):
    save(settings, fx_rows([D0, D2]) + fx_rows([D1], macro.CURRENCIES[1:-1]),
         [(D0, c, 1.0) for c in macro.CURRENCIES])
    values, _ = macro.load_macro(settings)
    assert values["date"].to_list() == [D0, D2]
    assert values.columns == ["date", *macro.CURRENCIES]
    assert values["USD"].to_list() == [1.0, 1.0]


def test_rates_fill_forward(settings):
    end = date(2002, 1, 4)
    rates = [(date(1998, 12, 30), c, 0.25) for c in macro.CURRENCIES] + [(end, "JPY", 1.0)]
    save(settings, fx_rows([D0, end]), rates)
    _, r = macro.load_macro(settings)
    assert r["date"][0] == D0 and r["date"][-1] == end
    assert r.height == (end - D0).days + 1
    assert r["JPY"].to_list() == [0.25] * (r.height - 1) + [1.0]
    assert r["EUR"].unique().to_list() == [0.25]


def test_rate_missing_at_start_is_error(settings):
    rates = [(D0, c, 1.0) for c in macro.CURRENCIES if c != "CHF"] + [(D1, "CHF", 1.0)]
    save(settings, fx_rows([D0, D1]), rates)
    with pytest.raises(ValueError, match="CHF"):
        macro.load_macro(settings)
