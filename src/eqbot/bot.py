"""Bot runner. Wires the modules together and owns the session loop.

Order of operations each poll, and the order matters:

  1. flatten checks   - force-flat time and daily loss run before anything
  2. regime           - decided once per session, sticky thereafter
  3. strategy         - only the one the regime permits may even be asked
  4. risk approval    - sizing and every refusal
  5. execution        - approval-only

TODO markers below are the agreed build order, not oversights.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pandas as pd

from eqbot.adaptive_tuner.tuner import Tuner
from eqbot.alerts import Alerter
from eqbot.config import Settings
from eqbot.data.historical import BarSource
from eqbot.execution.broker import Broker
from eqbot.execution.costs import CostModel
from eqbot.journal.store import Journal
from eqbot.regimes.classifier import Regime, RegimeCall, classify
from eqbot.risk.calendar import EventCalendar
from eqbot.risk.manager import Halt, RiskManager
from eqbot.strategies.base import Strategy
from eqbot.strategies.mean_reversion import MeanReversionStrategy
from eqbot.strategies.momentum import MomentumStrategy

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)

MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)


@dataclass
class Bot:
    settings: Settings
    _regimes: dict[str, RegimeCall] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s = self.settings
        self.costs = CostModel(s.spread_bps, s.slippage_bps)
        self.broker = Broker(s.api_key, s.api_secret, s.paper, self.costs)
        self.bars = BarSource(s.api_key, s.api_secret)
        self.journal = Journal(s.journal_path)
        self.calendar = EventCalendar(s.data_dir / "events.json")
        self.risk = RiskManager(s.risk, self.calendar)
        self.alerts = Alerter(s.telegram_token, s.telegram_chat)
        self.tuner = Tuner(s.params_path)
        self.params = self.tuner.load()
        self.tuner.assert_safe(self.params)
        self.strategies: list[Strategy] = [
            MomentumStrategy(self.params, s.opening_range_min, s.closing_window_et),
            MeanReversionStrategy(self.params),
        ]

    # ------------------------------------------------------------------ clock
    @staticmethod
    def now_et() -> datetime:
        return datetime.now(ET)

    @staticmethod
    def market_open(now: datetime) -> bool:
        if now.weekday() >= 5:
            return False
        o = now.replace(hour=MARKET_OPEN[0], minute=MARKET_OPEN[1], second=0, microsecond=0)
        c = now.replace(hour=MARKET_CLOSE[0], minute=MARKET_CLOSE[1], second=0, microsecond=0)
        return o <= now <= c

    @property
    def session(self) -> str:
        return self.now_et().date().isoformat()

    # ----------------------------------------------------------------- frames
    def session_frame(self, symbol: str) -> pd.DataFrame | None:
        """Today's minute bars for one symbol, oldest first."""
        try:
            df = self.bars.minute_bars([symbol], lookback_days=2)
        except Exception:
            log.exception("bar fetch failed for %s", symbol)
            return None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            if symbol not in df.index.get_level_values(0):
                return None
            df = df.xs(symbol, level=0)
        df = df.tz_convert(ET) if df.index.tz else df.tz_localize("UTC").tz_convert(ET)
        today = self.now_et().date()
        return df[df.index.date == today]

    # ----------------------------------------------------------------- regime
    def regime_for(self, symbol: str, df: pd.DataFrame) -> RegimeCall:
        """Decided once per session and cached. See module docstring."""
        key = f"{self.session}:{symbol}"
        if key in self._regimes:
            return self._regimes[key]
        if self.now_et().time() < self.settings.regime_decision_et:
            return RegimeCall(Regime.NO_TRADE, "before regime decision time", {})
        call = classify(df, self.params, self.settings.opening_range_min)
        self._regimes[key] = call
        self.journal.log("regime", {"symbol": symbol, "regime": call.regime.value,
                                    "reason": call.reason, "features": call.features},
                         session=self.session, symbol=symbol)
        self.alerts.send(f"[{symbol}] regime: {call.regime.value} — {call.reason}")
        log.info("[%s] regime %s: %s", symbol, call.regime.value, call.reason)
        return call

    # ------------------------------------------------------------------- step
    def step(self) -> str:
        now = self.now_et()
        if not self.market_open(now):
            return "market closed"

        equity = self.broker.equity()
        self.risk.roll_day(now, equity)

        flat = self.risk.must_flatten(now, equity)
        if flat is not Halt.NONE:
            if self.broker.positions():
                self.broker.flatten_all(flat.value)
                self.alerts.send(f"FLATTEN ALL — {flat.value}")
                self.journal.log("flatten", {"halt": flat.value, "equity": str(equity)},
                                 session=self.session)
            return f"halted: {flat.value}"

        notes = []
        for symbol in self.settings.symbols:
            df = self.session_frame(symbol)
            if df is None or df.empty:
                notes.append(f"{symbol}:no bars")
                continue

            call = self.regime_for(symbol, df)
            if not call.tradeable:
                notes.append(f"{symbol}:{call.regime.value}")
                continue

            for strat in self.strategies:
                if not strat.may_trade(call.regime):
                    continue
                signal = strat.evaluate(symbol, df, now)
                if signal is None:
                    notes.append(f"{symbol}:{strat.name} flat")
                    continue

                entry = self.costs.fill_price(float(df["close"].iloc[-1]), signal.side)
                decision = self.risk.approve(
                    signal, entry=entry, equity=equity,
                    open_positions=len(self.broker.positions()), now_et=now)

                if hasattr(decision, "qty"):
                    # TODO: attach a bracket (stop + target) rather than a bare
                    #       market order, and record entry_ts/px on the trade row.
                    self.broker.place(decision)
                    self.journal.log("entry", {"symbol": symbol, "strategy": strat.name,
                                               "regime": call.regime.value,
                                               "side": decision.side, "qty": decision.qty,
                                               "entry": entry, "stop": decision.stop,
                                               "reason": decision.reason},
                                     session=self.session, symbol=symbol)
                    self.alerts.send(f"[{symbol}] {decision.side.upper()} x{decision.qty} "
                                     f"({strat.name}) — {signal.reason}")
                    notes.append(f"{symbol}:{strat.name} ENTER")
                else:
                    self.journal.log("refused", {"symbol": symbol, "strategy": strat.name,
                                                 "reason": decision.reason,
                                                 "halt": decision.halt.value},
                                     session=self.session, symbol=symbol)
                    notes.append(f"{symbol}:{strat.name} refused({decision.reason[:40]})")

        # TODO: position management - trail stops, MAE/MFE tracking, target exits,
        #       and journal.close_trade() on every exit.
        return " | ".join(notes) or "idle"
