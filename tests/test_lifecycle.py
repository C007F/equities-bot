"""Full entry -> manage -> exit lifecycle against a fake broker.

Market hours make the real path untestable on demand, and a bot whose exit
logic is only exercised in production is a bot with untested exit logic.
"""
import json
import tempfile
import unittest
from datetime import datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from eqbot.bot import Bot
from eqbot.config import RiskLimits, Settings, TunableParams
from eqbot.execution.costs import CostModel
from eqbot.risk.calendar import Event, EventCalendar

ET = ZoneInfo("America/New_York")


class FakeBroker:
    def __init__(self, equity=100000.0):
        self._equity = Decimal(str(equity))
        self.held: dict[str, float] = {}
        self.orders: list = []
        self.closed: list = []
        self.costs = CostModel(1.0, 0.5)

    def equity(self): return self._equity
    def positions(self): return [type("P", (), {"symbol": s, "current_price": p})()
                                 for s, p in self.held.items()]
    def position_symbols(self): return set(self.held)
    def last_price(self, s): return self.held.get(s)
    def place(self, approval):
        self.orders.append(approval)
        self.held[approval.symbol] = 450.0
    def close_position(self, s, why): self.closed.append((s, why)); self.held.pop(s, None)
    def cancel_open_orders(self, s=None): pass
    def flatten_all(self, why): self.held.clear()
    def account_ok(self): return True, "fake"


def trending_frame(n=200, start=450.0, slope=0.03):
    """Up-trend with a volume surge in the last stretch.

    Flat volume gives relative_volume == 1.0 exactly, which the momentum gate
    (min_rvol 1.2) correctly rejects - so a fixture without a surge tests
    nothing but the filter.
    """
    # slope 0.03 on 450 gives ~20bps in the first 30 minutes, which is what a
    # real trend day looks like at the regime decision. The earlier 0.01 was a
    # flat day that the classifier correctly refused - a fixture, not a bug.
    idx = pd.date_range("2026-08-24 09:30", periods=n, freq="1min", tz=ET)
    close = start + np.arange(n) * slope
    vol = np.full(n, 1000.0)
    # Spike must be SHORTER than relative_volume's 20-bar window, or the
    # rolling mean rises with it and the ratio comes back to 1.0.
    vol[-5:] = 4000.0
    return pd.DataFrame({
        "open": close - 0.01, "high": close + 0.05, "low": close - 0.05,
        "close": close, "volume": vol,
    }, index=idx)


def settings(tmp: Path) -> Settings:
    return Settings(
        profile="test", trading_enabled=True, api_key="k", api_secret="s", env="paper", live_confirmed=False,
        symbols=("SPY",),
        risk=RiskLimits(Decimal("5000"), Decimal("0.005"), Decimal("0.02"), 2,
                        Decimal("0.25"), time(15, 55), 2, 45, 15, 30),
        params=TunableParams(), regime_decision_et=time(10, 0), opening_range_min=30,
        closing_window_et=time(15, 20), spread_bps=1.0, slippage_bps=0.5, poll_sec=5,
        log_level="CRITICAL", data_dir=tmp, telegram_token="", telegram_chat="")


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.s = settings(self.tmp)
        Bot.__post_init__ = Bot.__post_init__          # keep the real wiring
        self.bot = Bot.__new__(Bot)
        self.bot.settings = self.s
        self.bot._regimes = {}
        from eqbot.adaptive_tuner.tuner import Tuner
        from eqbot.alerts import Alerter
        from eqbot.execution.positions import PositionBook
        from eqbot.journal.store import Journal
        from eqbot.risk.manager import RiskManager
        from eqbot.strategies.mean_reversion import MeanReversionStrategy
        from eqbot.strategies.momentum import MomentumStrategy
        self.bot.costs = CostModel(1.0, 0.5)
        self.bot.broker = FakeBroker()
        self.bot.journal = Journal(self.tmp / "j.sqlite3")
        self.bot.book = PositionBook(self.tmp / "pos.json")
        cal = EventCalendar.__new__(EventCalendar)
        cal.path = self.tmp / "e.json"
        cal.events = [Event(datetime(2026, 12, 31).date(), time(16, 0), "horizon")]
        self.bot.calendar = cal
        self.bot.risk = RiskManager(self.s.risk, cal)
        self.bot.alerts = Alerter("", "")
        self.bot.tuner = Tuner(self.tmp / "params.json")
        self.bot.params = TunableParams()
        self.bot.strategies = [MomentumStrategy(self.bot.params, 30, time(15, 20)),
                               MeanReversionStrategy(self.bot.params)]
        self.now = datetime(2026, 8, 24, 11, 0, tzinfo=ET)
        self.bot.risk.roll_day(self.now, Decimal("100000"))

    def _enter(self, n=100):
        # 100 bars keeps us inside the ORB window (opening_range_min 30 +
        # orb_window_min 90); a full 200-bar session is correctly refused.
        df = trending_frame(n)
        self.bot._regimes.clear()
        from eqbot.regimes.classifier import Regime, RegimeCall
        self.bot._regimes[f"{self.bot.session}:SPY"] = RegimeCall(Regime.TREND, "test", {})
        self.bot.session_frame = lambda sym: df
        self.bot.now_et = staticmethod(lambda: self.now)
        return df

    def test_entry_creates_position_and_trade_row(self):
        self._enter()
        self.bot.step()
        self.assertEqual(len(self.bot.book), 1, "no position opened")
        pos = self.bot.book.get("SPY")
        self.assertGreater(pos.qty, 0)
        self.assertLess(pos.stop, pos.entry_px)          # long stop below entry

    def test_stop_exit_writes_a_closed_trade_with_excursions(self):
        df = self._enter()
        self.bot.step()
        pos = self.bot.book.get("SPY")
        crashed = df.copy()
        crashed.iloc[-1, crashed.columns.get_loc("close")] = pos.stop - 1.0
        self.bot.manage(self.now, {"SPY": crashed})
        self.assertEqual(len(self.bot.book), 0, "position survived its stop")
        rows = self.bot.journal.recent_trades()
        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(rows[0]["exit_px"])
        self.assertLess(rows[0]["pnl"], 0)
        self.assertLess(rows[0]["mae"], 0)

    def test_costs_are_charged_on_every_round_trip(self):
        df = self._enter()
        self.bot.step()
        pos = self.bot.book.get("SPY")
        self.bot.manage(self.now, {"SPY": df})
        if len(self.bot.book):                            # not stopped: force it
            self.bot.exit_position(pos, float(df["close"].iloc[-1]), "test", self.now)
        row = self.bot.journal.recent_trades()[0]
        self.assertGreater(row["costs"], 0, "round trip was free")

    def test_force_flat_closes_and_journals(self):
        self._enter()
        self.bot.step()
        late = self.now.replace(hour=15, minute=56)
        self.bot.step = Bot.step.__get__(self.bot)
        self.bot.now_et = staticmethod(lambda: late)
        self.bot.step()
        self.assertEqual(len(self.bot.book), 0)
        self.assertTrue(self.bot.journal.recent_trades()[0]["note"].startswith("exit:"))

    def test_one_position_per_symbol(self):
        self._enter()
        self.bot.step()
        self.bot.step()
        self.assertEqual(len(self.bot.book), 1)

    def test_loss_streak_triggers_cooldown(self):
        for _ in range(2):
            self.bot.risk.record_close(Decimal("-50"), self.now)
        self.assertIsNotNone(self.bot.risk.state.cooldown_until)


class StrategyGuards(unittest.TestCase):
    """Guards the backtest paid for, each one a bug that cost real money."""

    def setUp(self):
        from eqbot.config import TunableParams
        self.p = TunableParams()

    def test_orb_refuses_outside_its_window(self):
        from eqbot.strategies.momentum import OpeningRangeMomentum
        st = OpeningRangeMomentum(self.p, 30, time(15, 20))
        now = datetime(2026, 8, 24, 11, 0, tzinfo=ET)
        self.assertIsNotNone(st.evaluate("SPY", trending_frame(100), now))
        # 4 hours after the open the range is stale; every such trade lost.
        self.assertIsNone(st.evaluate("SPY", trending_frame(260), now))

    def test_stop_is_wider_than_the_round_trip(self):
        """A stop inside costs cannot win often enough to pay for itself."""
        from eqbot.execution.costs import CostModel
        from eqbot.strategies.momentum import OpeningRangeMomentum
        costs = CostModel(1.0, 0.5)
        st = OpeningRangeMomentum(self.p, 30, time(15, 20))
        df = trending_frame(100)
        sig = st.evaluate("SPY", df, datetime(2026, 8, 24, 11, 0, tzinfo=ET))
        entry = float(df["close"].iloc[-1])
        self.assertGreater(sig.risk_per_share(entry),
                           4.0 * costs.round_trip_cost(entry, 1))

    def test_stop_atr_exceeds_minute_atr(self):
        """5-minute ATR must be wider than 1-minute, or the fix did nothing."""
        from eqbot.features.core import atr, stop_atr
        df = trending_frame(200)
        self.assertGreater(stop_atr(df), float(atr(df).iloc[-1]))

    def test_time_stop_is_enforced(self):
        from eqbot.execution.positions import OpenPosition
        t0 = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        pos = OpenPosition(1, "SPY", "momentum_orb", "trend", "buy", 10,
                           450.0, t0.isoformat(), 447.0, 456.0)
        self.assertLess(pos.held_minutes(t0 + timedelta(minutes=30)),
                        self.p.max_hold_min)
        self.assertGreaterEqual(pos.held_minutes(t0 + timedelta(minutes=90)),
                                self.p.max_hold_min)
