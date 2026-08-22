"""Risk manager. Every order passes through `approve()`; nothing bypasses it.

Design rule: this module owns the word "no". Strategies propose, the manager
disposes, and there is no path from the tuner into any value here. Each check
returns a `Denial` with a reason so the journal records why a trade did not
happen, which is as informative as why one did.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from zoneinfo import ZoneInfo

from eqbot.config import RiskLimits
from eqbot.risk.calendar import EventCalendar
from eqbot.strategies.base import Signal

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)


# A stop must clear the cost of getting in and out by this multiple, or the
# trade cannot win often enough to pay for itself no matter how good the
# signal. Structural, not a preference - the tuner cannot reach it.
MIN_STOP_COST_MULT = 4.0


class Halt(str, Enum):
    NONE = "none"
    DAILY_LOSS = "daily_loss"
    COOLDOWN = "cooldown"
    FORCE_FLAT = "force_flat"
    EQUITY_FLOOR = "equity_floor"
    CALENDAR = "calendar"
    STALE_CALENDAR = "stale_calendar"


@dataclass(frozen=True)
class Denial:
    reason: str
    halt: Halt = Halt.NONE


@dataclass(frozen=True)
class Approval:
    symbol: str
    side: str
    qty: int
    stop: float
    notional: float
    reason: str


@dataclass
class DayState:
    """Reset every session. Persisted so a restart cannot wipe a loss limit."""
    day: str = ""
    start_equity: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    consecutive_losses: int = 0
    cooldown_until: datetime | None = None
    halted: Halt = Halt.NONE


class RiskManager:
    def __init__(self, limits: RiskLimits, calendar: EventCalendar,
                 costs=None) -> None:
        self.limits = limits
        self.calendar = calendar
        self.costs = costs
        self.state = DayState()

    # ---------------------------------------------------------------- session
    def roll_day(self, now_et: datetime, equity: Decimal) -> None:
        today = now_et.date().isoformat()
        if self.state.day != today:
            log.info("new session %s, start equity %s", today, equity)
            self.state = DayState(day=today, start_equity=equity)

    def record_close(self, pnl: Decimal, now_et: datetime) -> None:
        self.state.realized_pnl += pnl
        if pnl < 0:
            self.state.consecutive_losses += 1
            if self.state.consecutive_losses >= self.limits.cooldown_losses:
                self.state.cooldown_until = now_et + timedelta(minutes=self.limits.cooldown_minutes)
                log.warning("cooldown until %s after %d losses",
                            self.state.cooldown_until, self.state.consecutive_losses)
        else:
            self.state.consecutive_losses = 0

    # ------------------------------------------------------------ hard checks
    def must_flatten(self, now_et: datetime, equity: Decimal) -> Halt:
        """Conditions that close everything, not merely block new entries."""
        if now_et.time() >= self.limits.force_flat_et:
            return Halt.FORCE_FLAT
        if self.state.start_equity > 0:
            loss = (self.state.start_equity - equity) / self.state.start_equity
            if loss >= self.limits.max_daily_loss_pct:
                return Halt.DAILY_LOSS
        return Halt.NONE

    def approve(self, signal: Signal, *, entry: float, equity: Decimal,
                open_positions: int, now_et: datetime) -> Approval | Denial:
        lim = self.limits

        if equity < lim.equity_floor_usd:
            return Denial(f"equity {equity} below floor {lim.equity_floor_usd}",
                          Halt.EQUITY_FLOOR)
        flat = self.must_flatten(now_et, equity)
        if flat is not Halt.NONE:
            return Denial(f"{flat.value} active", flat)
        if self.state.cooldown_until and now_et < self.state.cooldown_until:
            return Denial(f"cooldown until {self.state.cooldown_until:%H:%M}", Halt.COOLDOWN)
        if open_positions >= lim.max_open_positions:
            return Denial(f"{open_positions} positions at cap {lim.max_open_positions}")

        if self.calendar.stale(now_et.date()):
            return Denial("event calendar is stale - refusing to trade blind",
                          Halt.STALE_CALENDAR)
        ev = self.calendar.blackout(now_et, lim.event_blackout_min_before,
                                    lim.event_blackout_min_after)
        if ev:
            return Denial(f"event blackout: {ev.label} at {ev.at:%H:%M}", Halt.CALENDAR)

        # ------------------------------------------------------------- sizing
        risk_per_share = signal.risk_per_share(entry)
        if risk_per_share <= 0:
            return Denial("stop is at or through the entry")

        if self.costs is not None:
            per_share_cost = self.costs.round_trip_cost(entry, 1)
            floor = MIN_STOP_COST_MULT * per_share_cost
            if risk_per_share < floor:
                return Denial(
                    f"stop {risk_per_share:.3f}/share is under {MIN_STOP_COST_MULT}x "
                    f"the {per_share_cost:.3f} round trip")
        budget = equity * lim.max_risk_per_trade_pct * Decimal(str(signal.strength))
        qty = int(budget / Decimal(str(risk_per_share)))
        if qty < 1:
            return Denial(f"risk budget {budget:.2f} buys under one share")

        notional = qty * entry
        cap = float(equity * lim.max_position_pct)
        if notional > cap:
            qty = int(cap / entry)
            notional = qty * entry
        if qty < 1:
            return Denial("position cap buys under one share")

        return Approval(signal.symbol, signal.side, qty, signal.stop, notional,
                        f"{signal.reason} | risk ${float(budget):.2f} over "
                        f"${risk_per_share:.2f}/share")
