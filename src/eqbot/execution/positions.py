"""Open-position tracking: stops, targets, MAE/MFE, and exit decisions.

The journal is worthless without this. A trade row with an entry and no exit
teaches the tuner nothing, and MAE/MFE are the only fields that distinguish
"the idea was wrong" from "the stop was too tight" - which are opposite fixes.

State is persisted every mutation. A restart mid-session must not lose a stop.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class OpenPosition:
    trade_id: int
    symbol: str
    strategy: str
    regime: str
    side: str                 # buy = long, sell = short
    qty: int
    entry_px: float
    entry_ts: str
    stop: float
    target: float | None
    # excursions in dollars, always signed from the position's point of view
    mae: float = 0.0          # worst unrealised
    mfe: float = 0.0          # best unrealised
    trail_high: float | None = None   # best price seen, for trailing
    params: dict = field(default_factory=dict)

    @property
    def long(self) -> bool:
        return self.side == "buy"

    def unrealised(self, px: float) -> float:
        d = px - self.entry_px
        return d * self.qty if self.long else -d * self.qty

    def update_excursions(self, px: float) -> None:
        u = self.unrealised(px)
        self.mae = min(self.mae, u)
        self.mfe = max(self.mfe, u)
        if self.trail_high is None:
            self.trail_high = px
        elif self.long:
            self.trail_high = max(self.trail_high, px)
        else:
            self.trail_high = min(self.trail_high, px)

    def held_minutes(self, now: datetime) -> float:
        try:
            t0 = datetime.fromisoformat(self.entry_ts)
        except (TypeError, ValueError):
            return 0.0
        if t0.tzinfo is None or now.tzinfo is None:
            return 0.0
        return (now - t0).total_seconds() / 60.0

    def stop_hit(self, px: float) -> bool:
        return px <= self.stop if self.long else px >= self.stop

    def target_hit(self, px: float) -> bool:
        if self.target is None:
            return False
        return px >= self.target if self.long else px <= self.target

    def trail_stop(self, atr_now: float, mult: float = 1.5) -> bool:
        """Ratchet the stop behind the best price. Never loosens it.

        A stop that can move against you is not a stop, so the max()/min()
        below are the whole point of the method.
        """
        if self.trail_high is None or atr_now <= 0:
            return False
        want = (self.trail_high - mult * atr_now) if self.long else (self.trail_high + mult * atr_now)
        moved = want > self.stop if self.long else want < self.stop
        if moved:
            self.stop = want
            return True
        return False


class PositionBook:
    """Persistent set of open positions, keyed by symbol (one per symbol)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.positions: dict[str, OpenPosition] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.exception("position state unreadable; starting empty")
            return
        for sym, d in (raw.get("positions") or {}).items():
            try:
                self.positions[sym] = OpenPosition(**d)
            except TypeError:
                log.warning("dropping unreadable position row for %s", sym)

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "positions": {s: asdict(p) for s, p in self.positions.items()},
        }, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def add(self, pos: OpenPosition) -> None:
        self.positions[pos.symbol] = pos
        self.save()

    def remove(self, symbol: str) -> OpenPosition | None:
        p = self.positions.pop(symbol, None)
        self.save()
        return p

    def get(self, symbol: str) -> OpenPosition | None:
        return self.positions.get(symbol)

    def __len__(self) -> int:
        return len(self.positions)

    def reconcile(self, broker_symbols: set[str]) -> list[str]:
        """Drop anything the broker no longer holds.

        A bracket filling at the exchange closes a position without telling us,
        so without this the book would keep phantom positions and refuse new
        entries against a cap that is not really full.
        """
        gone = [s for s in self.positions if s not in broker_symbols]
        for s in gone:
            log.info("reconcile: %s closed at the broker, dropping local row", s)
            self.positions.pop(s, None)
        if gone:
            self.save()
        return gone
