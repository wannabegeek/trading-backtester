"""Load project settings from config/settings.toml."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.toml"


@dataclass(frozen=True)
class HoldoutSettings:
    cutoff: datetime
    access_log: Path
    reserved_instruments: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Settings:
    data_root: Path
    holdout: HoldoutSettings


def _resolve(path: str | Path, base: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else base / p


def _parse_utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"holdout cutoff must include a timezone: {value!r}")
    return dt.astimezone(UTC)


def load_settings(path: Path | None = None) -> Settings:
    """Read settings. BACKTESTER_SETTINGS overrides the default file path."""
    path = path or Path(os.environ.get("BACKTESTER_SETTINGS", DEFAULT_SETTINGS))
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    base = PROJECT_ROOT if path == DEFAULT_SETTINGS else path.parent
    h = raw["holdout"]
    return Settings(
        data_root=_resolve(raw["data"]["root"], base),
        holdout=HoldoutSettings(
            cutoff=_parse_utc(h["cutoff"]),
            access_log=_resolve(h["access_log"], base),
            reserved_instruments=frozenset(i.upper() for i in h.get("reserved_instruments", [])),
        ),
    )
