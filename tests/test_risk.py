import unittest
from datetime import datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

from eqbot.config import RiskLimits
from eqbot.risk.calendar import Event, EventCalendar
from eqbot.risk.manager import Approval, Denial, Halt, RiskManager
from eqbot.strategies.base import Signal

ET = ZoneInfo("America/New_York")


def limits(**kw):
    base = dict(equity_floor_usd=Decimal("5000"),
                max_risk_per_trade_pct=Decimal("0.005"),
                max_daily_loss_pct=Decimal("0.02"), max_open_positions=2,
                max_position_pct=Decimal("0.25"), force_flat_et=time(15, 55),
                cooldown_losses=2, cooldown_minutes=45,
                event_blackout_min_before=15, event_blackout_min_after=30)
    base.update(kw)
    return RiskLimits(**base)


class FakeCal(EventCalendar):
    def __init__(self, events=None):
        self.path = Path("/nonexistent")
        self.events = ([Event(datetime(2026, 8, 24).date(), time(14, 0), "FOMC")]
                       if events is None else events)


class RiskRules(unittest.TestCase):
    def setUp(self):
        self.rm = RiskManager(limits(), FakeCal())
        self.now = datetime(2026, 8, 24, 10, 30, tzinfo=ET)
        self.rm.roll_day(self.now, Decimal("100000"))
        self.sig = Signal("SPY", "buy", "test", stop=449.0)

    def approve(self, **kw):
        args = dict(entry=450.0, equity=Decimal("100000"),
                    open_positions=0, now_et=self.now)
        args.update(kw)
        return self.rm.approve(self.sig, **args)

    def test_position_cap_binds_before_risk_budget_can_lever_up(self):
        """0.5% of 100k over a $1 stop wants 500 shares - $225k of SPY on a
        $100k account. The notional cap must cut it, and this is the whole
        reason both limits exist rather than just the risk budget."""
        a = self.approve()
        self.assertIsInstance(a, Approval)
        self.assertEqual(a.qty, 55)                       # 25k cap / $450
        self.assertLessEqual(a.notional, 100000 * 0.25)

    def test_risk_budget_binds_when_the_stop_is_wide(self):
        wide = Signal("SPY", "buy", "test", stop=400.0)   # $50 of risk a share
        a = self.rm.approve(wide, entry=450.0, equity=Decimal("100000"),
                            open_positions=0, now_et=self.now)
        self.assertEqual(a.qty, 10)                       # $500 budget / $50

    def test_equity_floor_refuses(self):
        d = self.approve(equity=Decimal("4999"))
        self.assertIsInstance(d, Denial)
        self.assertEqual(d.halt, Halt.EQUITY_FLOOR)

    def test_max_open_positions(self):
        self.assertIsInstance(self.approve(open_positions=2), Denial)

    def test_force_flat_time_blocks_entries(self):
        late = self.now.replace(hour=15, minute=56)
        self.assertEqual(self.rm.must_flatten(late, Decimal("100000")), Halt.FORCE_FLAT)

    def test_daily_loss_limit_flattens(self):
        self.assertEqual(self.rm.must_flatten(self.now, Decimal("97900")), Halt.DAILY_LOSS)
        self.assertEqual(self.rm.must_flatten(self.now, Decimal("98500")), Halt.NONE)

    def test_cooldown_after_consecutive_losses(self):
        self.rm.record_close(Decimal("-10"), self.now)
        self.assertIsInstance(self.approve(), Approval)
        self.rm.record_close(Decimal("-10"), self.now)
        d = self.approve(now_et=self.now + timedelta(minutes=10))
        self.assertIsInstance(d, Denial)
        self.assertEqual(d.halt, Halt.COOLDOWN)

    def test_a_win_clears_the_streak(self):
        self.rm.record_close(Decimal("-10"), self.now)
        self.rm.record_close(Decimal("+10"), self.now)
        self.assertEqual(self.rm.state.consecutive_losses, 0)

    def test_event_blackout(self):
        d = self.approve(now_et=datetime(2026, 8, 24, 13, 50, tzinfo=ET))
        self.assertIsInstance(d, Denial)
        self.assertEqual(d.halt, Halt.CALENDAR)

    def test_stale_calendar_refuses_to_trade(self):
        rm = RiskManager(limits(), FakeCal(events=[]))
        rm.roll_day(self.now, Decimal("100000"))
        d = rm.approve(self.sig, entry=450.0, equity=Decimal("100000"),
                       open_positions=0, now_et=self.now)
        self.assertEqual(d.halt, Halt.STALE_CALENDAR)

    def test_stop_through_entry_is_refused(self):
        bad = Signal("SPY", "buy", "x", stop=450.0)
        d = self.rm.approve(bad, entry=450.0, equity=Decimal("100000"),
                            open_positions=0, now_et=self.now)
        self.assertIsInstance(d, Denial)


class TradingGate(unittest.TestCase):
    """Observe-only must be the default, and it must actually block orders."""

    def test_default_is_observe_only(self):
        import os
        from eqbot.config import load_settings
        old = os.environ.pop("ENABLE_TRADING", None)
        try:
            self.assertFalse(load_settings().trading_enabled)
        finally:
            if old is not None:
                os.environ["ENABLE_TRADING"] = old

    def test_explicit_yes_arms_it(self):
        import os
        from eqbot.config import load_settings
        old = os.environ.get("ENABLE_TRADING")
        os.environ["ENABLE_TRADING"] = "yes"
        try:
            self.assertTrue(load_settings().trading_enabled)
        finally:
            if old is None:
                os.environ.pop("ENABLE_TRADING", None)
            else:
                os.environ["ENABLE_TRADING"] = old
