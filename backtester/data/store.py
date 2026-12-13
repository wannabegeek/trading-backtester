"""Local Parquet store for bars, queried with DuckDB.

Layout (one file per year keeps files small and rewrites cheap):

    data/bars/source=<source>/instrument=<instrument>/timeframe=<tf>/<year>.parquet

This module does NOT enforce the locked reserve. Research code must load
bars through ``backtester.data.loader.load_bars``, which does.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import duckdb
import polars as pl

from backtester.data.schema import BAR_SCHEMA


class BarStore:
    def __init__(self, root: Path):
        self.root = Path(root) / "bars"

    def _dir(self, source: str, instrument: str, timeframe: str) -> Path:
        return (self.root / f"source={source}" / f"instrument={instrument}"
                / f"timeframe={timeframe}")

    def write(self, bars: pl.DataFrame) -> int:
        """Upsert bars. Existing rows with the same timestamp are replaced."""
        if bars.is_empty():
            return 0
        bars = bars.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA)
        written = 0
        keys = ["source", "instrument", "timeframe"]
        bars = bars.with_columns(pl.col("timestamp").dt.year().alias("_year"))
        for (source, instrument, timeframe, year), part in bars.group_by(keys + ["_year"]):
            path = self._dir(source, instrument, timeframe) / f"{year}.parquet"
            part = part.drop("_year")
            if path.exists():
                part = pl.concat([pl.read_parquet(path), part])
            part = part.unique(subset="timestamp", keep="last").sort("timestamp")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            part.write_parquet(tmp)
            tmp.replace(path)
            written += part.height
        return written

    def read_unguarded(self, instrument: str, timeframe: str, source: str,
                       start: datetime | None = None, end: datetime | None = None) -> pl.DataFrame:
        """Read bars in [start, end). Ignores the locked reserve: use load_bars instead."""
        folder = self._dir(source, instrument.upper(), timeframe)
        files = sorted(folder.glob("*.parquet"))
        if not files:
            return pl.DataFrame(schema=BAR_SCHEMA)
        where, params = [], []
        if start is not None:
            where.append("timestamp >= ?")
            params.append(start)
        if end is not None:
            where.append("timestamp < ?")
            params.append(end)
        sql = f"SELECT * FROM read_parquet(?) {'WHERE ' + ' AND '.join(where) if where else ''} " \
              "ORDER BY timestamp"
        with duckdb.connect() as con:
            con.execute("SET TimeZone = 'UTC'")
            table = con.sql(sql, params=[[str(f) for f in files], *params]).to_arrow_table()
        df = pl.from_arrow(table)
        return df.select(list(BAR_SCHEMA)).cast(BAR_SCHEMA)

    def instruments(self, source: str) -> list[str]:
        folder = self.root / f"source={source}"
        return sorted(p.name.split("=", 1)[1] for p in folder.glob("instrument=*"))
