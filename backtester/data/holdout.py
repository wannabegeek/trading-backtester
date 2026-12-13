"""The locked reserve.

No bar at or after the reserve cutoff, and no bar of a reserved instrument,
is returned unless the caller passes ``holdout=True`` with a reason. Every
such access is appended to a JSONL log with the time, caller's reason,
request and git commit, so reserve use is visible after the fact.
"""

from __future__ import annotations

import getpass
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from backtester.config import PROJECT_ROOT, HoldoutSettings


class HoldoutAccessError(PermissionError):
    """Raised when a request would touch the locked reserve without holdout=True."""


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=5, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


class HoldoutGuard:
    def __init__(self, settings: HoldoutSettings):
        self.settings = settings

    def check(self, instrument: str, start: datetime | None, end: datetime | None,
              holdout: bool, reason: str | None) -> tuple[datetime | None, datetime | None]:
        """Validate a request and return the effective (start, end) range.

        Without holdout, `end` is clipped to the cutoff only if the caller left
        it open; an explicit end after the cutoff is refused, so a request can
        never silently return less than the caller thinks it asked for.
        """
        cutoff = self.settings.cutoff
        reserved_instrument = instrument.upper() in self.settings.reserved_instruments
        if not holdout:
            if reserved_instrument:
                raise HoldoutAccessError(
                    f"{instrument} is a reserved instrument; pass holdout=True with a reason")
            if start is not None and start >= cutoff:
                raise HoldoutAccessError(
                    f"start {start.isoformat()} is inside the locked reserve "
                    f"(cutoff {cutoff.isoformat()})")
            if end is not None and end > cutoff:
                raise HoldoutAccessError(
                    f"end {end.isoformat()} is after the reserve cutoff {cutoff.isoformat()}; "
                    "end at or before the cutoff, or pass holdout=True with a reason")
            return start, end if end is not None else cutoff
        if not reason or not reason.strip():
            raise HoldoutAccessError("holdout=True needs a reason, which is logged")
        self._log(instrument, start, end, reason)
        return start, end

    def _log(self, instrument: str, start: datetime | None, end: datetime | None,
             reason: str) -> None:
        entry = {
            "at": datetime.now(UTC).isoformat(),
            "user": getpass.getuser(),
            "instrument": instrument.upper(),
            "start": start.isoformat() if start else None,
            "end": end.isoformat() if end else None,
            "reason": reason.strip(),
            "commit": _git_commit(),
        }
        path = Path(self.settings.access_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def access_log(self) -> list[dict]:
        path = Path(self.settings.access_log)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
