"""Daily prices for many coins in USDT, from Binance's public archive.

    python -m backtester.data.coins    # download, or refresh

Free, public and needs no account. Unlike a live price feed it keeps coins that
collapsed or were removed. Names get reused (Luna's went to a new coin after it
collapsed), so a gap in trading starts a new coin: "LUNA", then "LUNA#2".

The locked reserve applies here too: nothing on or after the cutoff is requested,
saved or loaded. Design: docs/superpowers/specs/2026-12-29-crypto-trends-design.md
"""

from __future__ import annotations

import http.client
import io
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from backtester.config import Settings, load_settings
from backtester.data.holdout import HoldoutGuard

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision"
ROOT = "data/spot/monthly/klines/"
QUOTE = "USDT"
GAP_DAYS = 3  # this many days in a row without a trade starts a new coin
RETRIES, RETRY_WAIT = 4, 3

_LEVERAGED = {
    f"{coin}{side}" for side in ("UP", "DOWN") for coin in (
        "1INCH", "AAVE", "ADA", "BCH", "BNB", "BTC", "DOT", "EOS", "ETH", "FIL", "LINK", "LTC",
        "SUSHI", "SXP", "TRX", "UNI", "XLM", "XRP", "XTZ", "YFI")
} | {f"{coin}{side}" for side in ("BULL", "BEAR") for coin in ("", "BNB", "EOS", "ETH", "XRP")}

EXCLUDED = frozenset({
    # Meant to be worth a dollar, including failed ones
    "AEUR", "BKRW", "BUSD", "DAI", "EURI", "FDUSD", "PAX", "SUSD", "TUSD", "USD1", "USDC", "USDP",
    "USDS", "USDSB", "UST", "USTC", "XUSD",
    "AUD", "EUR", "GBP",               # ordinary currencies
    "PAXG",                            # gold
    "BETH", "BNSOL", "WBETH", "WBTC",  # copies of another coin
} | _LEVERAGED)

PRICES = ("open", "high", "low", "close")
SCHEMA = {"symbol": pl.String, "date": pl.Date,
          **{k: pl.Float64 for k in (*PRICES, "volume")}}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "backtester/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _fetch(get: Callable[[str], bytes], url: str) -> bytes:
    for attempt in range(RETRIES + 1):
        try:
            return get(url)
        except (OSError, http.client.HTTPException):
            if attempt == RETRIES:
                raise
            time.sleep(RETRY_WAIT * (attempt + 1))


def _list(get: Callable[[str], bytes], prefix: str) -> list[str]:
    """Folders and files directly under ``prefix``."""
    out, marker = [], ""
    while True:
        query = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "marker": marker})
        text = _fetch(get, f"{LIST_URL}?{query}").decode()
        found = re.findall(r"<CommonPrefixes><Prefix>(.*?)</Prefix>|<Key>(.*?)</Key>", text)
        out += [a or b for a, b in found]
        if "<IsTruncated>true</IsTruncated>" not in text:
            return out
        after = re.search(r"<NextMarker>(.*?)</NextMarker>", text)
        marker = after[1] if after else out[-1]


def _cutoff(settings: Settings) -> date:
    return HoldoutGuard(settings.holdout).check("COINS", None, None, False, None)[1].date()


def _path(settings: Settings) -> Path:
    return settings.data_root / "crypto" / "coins.parquet"


def _parse(raw: bytes, symbol: str, month: str) -> list[tuple]:
    """One month's rows. Dates are in milliseconds in older files, microseconds in newer."""
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines = z.read(z.namelist()[0]).decode().split()
    rows = []
    for line in lines:
        f = line.split(",")
        if not f[0].isdigit():
            continue  # a heading
        stamp = int(f[0])
        day = datetime.fromtimestamp(stamp / (1e6 if stamp > 1e14 else 1e3), UTC)
        if f"{day:%Y-%m %H%M%S}" != f"{month} 000000":
            raise ValueError(f"{symbol} {month}: a row for {day}, outside the file's month")
        rows.append((symbol, day.date(), *(float(f[i]) for i in (1, 2, 3, 4, 7))))
    return rows


def _check(df: pl.DataFrame) -> None:
    ok = (pl.all_horizontal(pl.col(*PRICES, "volume").is_finite()) & (pl.col("low") > 0)
          & (pl.col("volume") >= 0)
          & (pl.col("high") >= pl.max_horizontal("open", "close", "low"))
          & (pl.col("low") <= pl.min_horizontal("open", "close")))
    bad = df.filter(~ok)
    if len(bad):
        raise ValueError(f"bad prices for {bad['symbol'][0]} on {bad['date'][0]}, "
                         f"{len(bad)} rows in all")
    if df.select("symbol", "date").is_duplicated().any():
        raise ValueError("a day is repeated")


def download(settings: Settings, get: Callable[[str], bytes] = _get, workers: int = 8
             ) -> list[str]:
    """Fetch every coin and save them together, or raise and leave any saved file alone.

    Each monthly file is kept, so a download that stops part way can be resumed."""
    cutoff = f"{_cutoff(settings):%Y-%m}"
    keep = settings.data_root / "raw" / "binance"
    keep.mkdir(parents=True, exist_ok=True)
    names = [p.rstrip("/").split("/")[-1] for p in _list(get, ROOT)]
    symbols = sorted(n[:-len(QUOTE)] for n in names
                     if n.endswith(QUOTE) and n[:-len(QUOTE)] not in EXCLUDED | {""})

    def files(symbol: str) -> list[tuple[str, str, str]]:
        found = _list(get, f"{ROOT}{symbol}{QUOTE}/1d/")
        months = [re.search(r"-1d-(\d{4}-\d\d)\.zip$", k) for k in found]
        return [(symbol, m[1], k) for k, m in zip(found, months, strict=True)
                if m and m[1] < cutoff]

    def fetch(job: tuple[str, str, str]) -> list[tuple]:
        symbol, month, key = job
        path = keep / key.split("/")[-1]
        if not path.exists():
            raw = _fetch(get, f"{FILE_URL}/{key}")
            rows = _parse(raw, symbol, month)
            part = path.with_suffix(".part")
            part.write_bytes(raw)
            part.replace(path)
            return rows
        return _parse(path.read_bytes(), symbol, month)

    with ThreadPoolExecutor(workers) as pool:
        jobs = [j for found in pool.map(files, symbols) for j in found]
        rows = [r for found in pool.map(fetch, jobs) for r in found]
    df = pl.DataFrame(rows, schema=SCHEMA, orient="row").sort("symbol", "date")
    _check(df)
    path = _path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)
    return df["symbol"].unique().sort().to_list()


def load_coins(settings: Settings | None = None) -> pl.DataFrame:
    """coin, date, prices and volume in dollars, for days with trades only."""
    settings = settings or load_settings()
    df = (pl.read_parquet(_path(settings))
          .filter((pl.col("date") < _cutoff(settings)) & (pl.col("volume") > 0)
                  & ~pl.col("symbol").is_in(list(EXCLUDED)))
          .sort("symbol", "date"))
    new = (pl.col("date").diff().dt.total_days() > GAP_DAYS).fill_null(False)
    return (df.with_columns(part=new.cast(pl.Int32).cum_sum().over("symbol") + 1)
            .with_columns(coin=pl.when(pl.col("part") == 1).then(pl.col("symbol"))
                          .otherwise(pl.format("{}#{}", "symbol", "part")))
            .select("coin", "date", *PRICES, "volume").sort("coin", "date"))


def _by_name(coins: pl.DataFrame) -> pl.DataFrame:
    return (coins.with_columns(name=pl.col("coin").str.split("#").list.first())
            .sort("name", "date"))


def gaps(coins: pl.DataFrame) -> pl.DataFrame:
    """Every stretch of days without trades between two days with them."""
    return (_by_name(coins)
            .with_columns(before=pl.col("date").shift(1).over("name"))
            .with_columns(days=(pl.col("date") - pl.col("before")).dt.total_days() - 1)
            .filter(pl.col("days") > 0)
            .select(coin="name", **{"from": "before"}, to="date", days="days"))


def jumps(coins: pl.DataFrame, factor: float = 3.0) -> pl.DataFrame:
    """Days a coin closed, or opened, more than ``factor`` times above or below the last close."""
    def far(ratio: pl.Expr) -> pl.Expr:
        return (ratio > factor) | (ratio < 1 / factor)

    return (coins.sort("coin", "date")
            .with_columns(before=pl.col("close").shift(1).over("coin"))
            .filter(far(pl.col("close") / pl.col("before"))
                    | far(pl.col("open") / pl.col("before")))
            .select("coin", "date", "before", "open", "close", "volume"))


def main() -> int:
    """Download, then print coverage and jumps. Prints no strategy results."""
    settings = load_settings()
    print(f"{len(download(settings, workers=16))} names saved")
    df = load_coins(settings)
    print(f"{df['coin'].n_unique()} coins, {df['date'].min()} to {df['date'].max()}")
    with pl.Config(tbl_rows=200, tbl_hide_dataframe_shape=True, float_precision=6):
        print("Days without trades:", gaps(df), "Moves over threefold:", jumps(df), sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
