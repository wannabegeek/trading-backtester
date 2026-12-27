"""Daily exchange rates and central bank policy rates for eight currencies.

    python -m backtester.data.macro    # download, or refresh

Exchange rates are the Federal Reserve's daily noon rates, from FRED. Policy
rates are from the Bank for International Settlements. Both are free and need
no key. Prices are mid rates, with no spread.

The locked reserve applies here too: rows on or after the cutoff are dropped
before anything is saved, and again on loading.
"""

from __future__ import annotations

import csv
import io
import re
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from backtester.config import Settings, load_settings
from backtester.data.holdout import HoldoutGuard

CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD")
# currency -> (FRED series, whether it is quoted as USD per unit)
FRED = {
    "EUR": ("DEXUSEU", True), "GBP": ("DEXUSUK", True), "JPY": ("DEXJPUS", False),
    "CHF": ("DEXSZUS", False), "AUD": ("DEXUSAL", True), "NZD": ("DEXUSNZ", True),
    "CAD": ("DEXCAUS", False),
}
BIS_AREAS = {"USD": "US", "EUR": "XM", "GBP": "GB", "JPY": "JP", "CHF": "CH", "AUD": "AU",
             "NZD": "NZ", "CAD": "CA"}

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd={}&coed={}"
BIS_URL = "https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip"

START = date(1998, 12, 1)  # a month early: many rates are blank on 1 January 1999
MAX_STALE = timedelta(days=10)
BLANK = ("", ".", "NaN")
DAY = re.compile(r"\d{4}-\d{2}-\d{2}")

FX_SCHEMA = {"date": pl.Date, "currency": pl.String, "usd_value": pl.Float64}
RATE_SCHEMA = {"date": pl.Date, "currency": pl.String, "rate": pl.Float64}


def _get(url: str) -> bytes:
    # urllib's default headers on purpose: FRED never answers a custom client name.
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def _cutoff(settings: Settings) -> date:
    """First reserved day. Refuses if any of the pairs is itself reserved."""
    guard = HoldoutGuard(settings.holdout)
    for cur, (_, usd_per_unit) in FRED.items():
        pair = f"{cur}USD" if usd_per_unit else f"USD{cur}"
        _, end = guard.check(pair, None, None, False, None)
    return end.date()


def _folder(settings: Settings) -> Path:
    return settings.data_root / "macro"


def parse_fred(text: str, currency: str) -> pl.DataFrame:
    """One FRED series as the USD value of one unit of ``currency``."""
    series, usd_per_unit = FRED[currency]
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != ["observation_date", series]:
        raise ValueError(f"FRED did not return the {series} series for {currency}")
    out = [(date.fromisoformat(d), currency, float(v) if usd_per_unit else 1 / float(v))
           for d, v in rows[1:] if v not in BLANK]
    return pl.DataFrame(out, schema=FX_SCHEMA, orient="row")


def parse_bis(zipped: bytes) -> pl.DataFrame:
    """Daily policy rates, in percent, from the BIS bulk file (one row per series)."""
    currency = {area: cur for cur, area in BIS_AREAS.items()}
    out = []
    with zipfile.ZipFile(io.BytesIO(zipped)) as z, z.open(z.namelist()[0]) as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
        head = next(reader)
        freq, area = head.index("FREQ"), head.index("REF_AREA")
        days = [(i, date.fromisoformat(h)) for i, h in enumerate(head) if DAY.fullmatch(h)]
        for row in reader:
            if row[freq] == "D" and row[area] in currency:
                cur = currency[row[area]]
                out += [(d, cur, float(row[i])) for i, d in days if row[i] not in BLANK]
    return pl.DataFrame(out, schema=RATE_SCHEMA, orient="row")


def _clip(df: pl.DataFrame, cutoff: date) -> pl.DataFrame:
    return df.filter((pl.col("date") >= START) & (pl.col("date") < cutoff))


def _check_complete(df: pl.DataFrame, currencies: tuple[str, ...], cutoff: date) -> None:
    for cur in currencies:
        last = df.filter(pl.col("currency") == cur)["date"].max()
        if last is None or last < cutoff - MAX_STALE:
            raise ValueError(f"incomplete download for {cur}: last date is {last}")


def download(settings: Settings, get: Callable[[str], bytes] = _get) -> None:
    """Fetch both sources and save them, or raise and leave existing files alone."""
    cutoff = _cutoff(settings)
    fx = pl.concat([
        parse_fred(get(FRED_URL.format(series, START, cutoff - timedelta(days=1))).decode(), cur)
        for cur, (series, _) in FRED.items()])
    fx, rates = _clip(fx, cutoff), _clip(parse_bis(get(BIS_URL)), cutoff)
    _check_complete(fx, CURRENCIES[1:], cutoff)
    _check_complete(rates, CURRENCIES, cutoff)
    folder = _folder(settings)
    folder.mkdir(parents=True, exist_ok=True)
    fx.write_parquet(folder / "fx.parquet")
    rates.write_parquet(folder / "rates.parquet")


def load_macro(settings: Settings | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(values, rates), each with ``date`` and one column per currency.

    ``values``: USD per unit, on days when all seven have a price.
    ``rates``: percent, every calendar day over the same span. A blank takes
    the last published rate.
    """
    settings = settings or load_settings()
    cutoff, folder = _cutoff(settings), _folder(settings)
    fx = _clip(pl.read_parquet(folder / "fx.parquet"), cutoff)
    values = (fx.pivot(on="currency", index="date", values="usd_value").drop_nulls().sort("date")
              .with_columns(USD=pl.lit(1.0)).select("date", *CURRENCIES))

    first, last = values["date"][0], values["date"][-1]
    wide = (_clip(pl.read_parquet(folder / "rates.parquet"), cutoff)
            .pivot(on="currency", index="date", values="rate"))
    days = pl.DataFrame({"date": pl.date_range(START, last, "1d", eager=True)})
    rates = (days.join(wide, on="date", how="left").sort("date")
             .with_columns(pl.exclude("date").forward_fill())
             .filter(pl.col("date") >= first))
    for cur in CURRENCIES:
        if cur not in rates.columns or rates[cur].null_count():
            raise ValueError(f"no policy rate for {cur} on {first}")
    return values, rates.select("date", *CURRENCIES)


def main() -> int:
    settings = load_settings()
    download(settings)
    for name in ("fx", "rates"):  # coverage only: no prices are printed
        df = pl.read_parquet(_folder(settings) / f"{name}.parquet")
        print(name)
        for cur, first, last, n in (df.group_by("currency").agg(
                first=pl.col("date").min(), last=pl.col("date").max(), rows=pl.len())
                .sort("currency").iter_rows()):
            print(f"  {cur}  {first} to {last}  {n} days")
    return 0


if __name__ == "__main__":
    sys.exit(main())
