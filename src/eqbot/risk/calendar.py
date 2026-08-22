"""Economic event blackout. v1 is a static calendar, on purpose.

A wrong calendar is worse than no calendar, so unknown dates are NOT treated
as clear: `stale()` reports when the file is out of date and the bot refuses
to trade rather than assuming a quiet day.

TODO: replace the hand-maintained list with an actual feed.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    day: date
    at: time
    label: str


class EventCalendar:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.events: list[Event] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            log.warning("no event calendar at %s - every day counts as unknown", self.path)
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.exception("event calendar unreadable")
            return
        for row in raw.get("events", []):
            try:
                hh, mm = row["at"].split(":")
                self.events.append(Event(date.fromisoformat(row["date"]),
                                         time(int(hh), int(mm)), row.get("label", "")))
            except Exception:
                log.warning("skipping malformed calendar row: %r", row)

    def stale(self, today: date) -> bool:
        """True when the calendar cannot speak for today."""
        if not self.events:
            return True
        return max(e.day for e in self.events) < today

    def blackout(self, now_et: datetime, before_min: int, after_min: int) -> Event | None:
        for e in self.events:
            if e.day != now_et.date():
                continue
            stamp = datetime.combine(e.day, e.at, tzinfo=ET)
            if stamp - timedelta(minutes=before_min) <= now_et <= stamp + timedelta(minutes=after_min):
                return e
        return None
