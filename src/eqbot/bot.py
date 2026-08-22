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
import json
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
from eqbot.execution.positions import OpenPosition, PositionBook
from eqbot.journal.store import Journal
from eqbot.regimes.classifier import Regime, RegimeCall, classify
from eqbot.risk.calendar import EventCalendar
from eqbot.risk.manager import Halt, RiskManager
from eqbot.strategies.base import Strategy
from eqbot.strategies.mean_reversion import MeanReversionStrategy
from eqbot.strategies.momentum import CloseContinuation, OpeningRangeMomentum

ET = ZoneInfo("America/New_York")
log = logging.getLogger(__name__)

MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)


def regular_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only 09:30-16:00 Eastern.

    IEX returns extended-hours bars. Left in, the "opening range" was the half
    hour from 08:00, session drift was measured from a pre-market print, and
    the regime was decided before the market opened. Every downstream number
    was describing a session that had not started.
    """
    from datetime import time as _t
    if df is None or df.empty:
        return df
    t = df.index.time
    return df[(t >= _t(*MARKET_OPEN)) & (t < _t(*MARKET_CLOSE))]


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
        self.book = PositionBook(s.data_dir / "positions.json")
        self._frame_cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._frame_ttl = 20.0
        self.calendar = EventCalendar(s.calendar_path)
        self.risk = RiskManager(s.risk, self.calendar, self.costs)
        self.alerts = Alerter(s.telegram_token, s.telegram_chat)
        self.tuner = Tuner(s.params_path)
        self.params = self.tuner.load()
        self.tuner.assert_safe(self.params)
        self.strategies: list[Strategy] = [
            OpeningRangeMomentum(self.params, s.opening_range_min, s.closing_window_et),
            CloseContinuation(self.params, s.opening_range_min, s.closing_window_et),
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
        """Today's minute bars for one symbol, oldest first.

        Cached for the length of one bar: the loop polls every few seconds but
        minute bars only change once a minute, and refetching turned a 2-symbol
        bot into a rate-limit problem.
        """
        import time as _time
        hit = self._frame_cache.get(symbol)
        if hit and (_time.time() - hit[0]) < self._frame_ttl:
            return hit[1]
        try:
            df = self.bars.minute_bars([symbol], lookback_days=2)
        except Exception:
            log.exception("bar fetch failed for %s", symbol)
            return hit[1] if hit else None
        if df is None or df.empty:
            return None
        if isinstance(df.index, pd.MultiIndex):
            if symbol not in df.index.get_level_values(0):
                return None
            df = df.xs(symbol, level=0)
        df = df.tz_convert(ET) if df.index.tz else df.tz_localize("UTC").tz_convert(ET)
        today = self.now_et().date()
        out = regular_hours(df[df.index.date == today])
        import time as _time
        self._frame_cache[symbol] = (_time.time(), out)
        return out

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

    # ----------------------------------------------------------- tuner input
    def load_sessions(self, days: int = 20) -> dict[str, list[pd.DataFrame]]:
        """Historical bars split into per-day frames, for replay.

        Today is excluded: an unfinished session would score every strategy on
        a truncated afternoon and flatter whichever one exits early.
        """
        out: dict[str, list[pd.DataFrame]] = {}
        today = self.now_et().date()
        for sym in self.settings.symbols:
            try:
                df = self.bars.minute_bars([sym], lookback_days=days)
            except Exception:
                log.exception("history fetch failed for %s", sym)
                continue
            if df is None or df.empty:
                continue
            if isinstance(df.index, pd.MultiIndex):
                if sym not in df.index.get_level_values(0):
                    continue
                df = df.xs(sym, level=0)
            df = df.tz_convert(ET) if df.index.tz else df.tz_localize("UTC").tz_convert(ET)
            frames = []
            for day, chunk in df.groupby(df.index.date):
                if day >= today:
                    continue
                chunk = regular_hours(chunk)
                if len(chunk) < 60:
                    continue
                frames.append(chunk)
            if frames:
                out[sym] = frames
        return out

    # -------------------------------------------------------------- positions
    def manage(self, now: datetime, frames: dict[str, pd.DataFrame]) -> list[str]:
        """Stops, targets, trailing and time exits for everything open.

        Runs before entries so a symbol that just stopped out frees its slot
        in the same pass rather than blocking the cap until the next poll.
        """
        notes: list[str] = []
        held = self.broker.position_symbols()
        for sym in self.book.reconcile(held):
            notes.append(f"{sym}:reconciled")

        for sym, pos in list(self.book.positions.items()):
            df = frames.get(sym)
            px = (float(df["close"].iloc[-1]) if df is not None and not df.empty
                  else self.broker.last_price(sym))
            if px is None:
                notes.append(f"{sym}:no mark")
                continue

            pos.update_excursions(px)

            why = None
            if pos.stop_hit(px):
                why = "stop"
            elif pos.target_hit(px):
                why = "target"
            elif now.time() >= self.settings.risk.force_flat_et:
                why = "force_flat"
            elif pos.held_minutes(now) >= self.params.max_hold_min:
                why = "time_stop"

            if why is None and df is not None and len(df) > 15:
                from eqbot.features.core import atr as _atr
                a = float(_atr(df).iloc[-1])
                if pos.mfe > 0 and pos.trail_stop(a):
                    self.book.save()
                    notes.append(f"{sym}:trail->{pos.stop:.2f}")

            if why:
                self.exit_position(pos, px, why, now)
                notes.append(f"{sym}:EXIT {why}")
            else:
                self.book.save()
        return notes

    def exit_position(self, pos: OpenPosition, px: float, why: str,
                      now: datetime) -> None:
        """Close at the broker, then write the trade row. Order matters:
        a crash between the two leaves an open position with no journal entry,
        which reconcile() can spot; the reverse leaves a phantom exit."""
        self.broker.cancel_open_orders(pos.symbol)
        self.broker.close_position(pos.symbol, why)

        exit_px = self.costs.fill_price(px, "sell" if pos.long else "buy")
        gross = pos.unrealised(exit_px)
        costs = self.costs.round_trip_cost(pos.entry_px, pos.qty)
        net = gross - costs

        self.journal.close_trade(
            pos.trade_id, exit_ts=now.isoformat(timespec="seconds"), exit_px=exit_px,
            pnl=net, costs=costs, mae=pos.mae, mfe=pos.mfe,
            note=f"exit:{why}")
        self.journal.log("exit", {"symbol": pos.symbol, "why": why, "px": exit_px,
                                  "pnl": net, "costs": costs,
                                  "mae": pos.mae, "mfe": pos.mfe},
                         session=self.session, symbol=pos.symbol)
        self.risk.record_close(Decimal(str(net)), now)
        self.book.remove(pos.symbol)
        tag = "WIN" if net > 0 else "LOSS"
        self.alerts.send(f"[{pos.symbol}] {tag} {net:+.2f} ({why}) "
                         f"MAE {pos.mae:+.0f} MFE {pos.mfe:+.0f}")
        log.info("EXIT %s %s net %+.2f (mae %+.0f mfe %+.0f)",
                 pos.symbol, why, net, pos.mae, pos.mfe)

    # ------------------------------------------------------------------- step
    def step(self) -> str:
        now = self.now_et()
        if not self.market_open(now):
            return "market closed"

        equity = self.broker.equity()
        self.risk.roll_day(now, equity)

        flat = self.risk.must_flatten(now, equity)
        if flat is not Halt.NONE:
            if self.book.positions or self.broker.positions():
                # Close the journal rows first: flatten_all() wipes the broker
                # side, after which the exit price and excursions are lost.
                for pos in list(self.book.positions.values()):
                    px = self.broker.last_price(pos.symbol) or pos.entry_px
                    self.exit_position(pos, px, flat.value, now)
                self.broker.flatten_all(flat.value)
                self.alerts.send(f"FLATTEN ALL — {flat.value}")
                self.journal.log("flatten", {"halt": flat.value, "equity": str(equity)},
                                 session=self.session)
            return f"halted: {flat.value}"

        frames = {sym: self.session_frame(sym) for sym in self.settings.symbols}
        notes = self.manage(now, frames)

        for symbol in self.settings.symbols:
            df = frames.get(symbol)
            if df is None or df.empty:
                notes.append(f"{symbol}:no bars")
                continue
            if self.book.get(symbol) is not None:
                notes.append(f"{symbol}:holding")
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
                    if not self.settings.trading_enabled:
                        self.journal.log("would_enter",
                                         {"symbol": symbol, "strategy": strat.name,
                                          "regime": call.regime.value,
                                          "side": decision.side, "qty": decision.qty,
                                          "entry": entry, "stop": decision.stop,
                                          "reason": decision.reason},
                                         session=self.session, symbol=symbol)
                        notes.append(f"{symbol}:{strat.name} WOULD-ENTER "
                                     f"{decision.side} x{decision.qty}")
                        break
                    self.broker.place(decision)
                    trade_id = self.journal.open_trade(
                        session=self.session, symbol=symbol, strategy=strat.name,
                        regime=call.regime.value, side=decision.side, qty=decision.qty,
                        entry_ts=now.isoformat(timespec="seconds"), entry_px=entry,
                        stop=decision.stop,
                        params=json.dumps(self.params.as_dict()),
                        note=signal.reason)
                    self.book.add(OpenPosition(
                        trade_id=trade_id, symbol=symbol, strategy=strat.name,
                        regime=call.regime.value, side=decision.side, qty=decision.qty,
                        entry_px=entry, entry_ts=now.isoformat(timespec="seconds"),
                        stop=decision.stop, target=signal.target,
                        params=self.params.as_dict()))
                    self.journal.log("entry", {"symbol": symbol, "strategy": strat.name,
                                               "regime": call.regime.value,
                                               "side": decision.side, "qty": decision.qty,
                                               "entry": entry, "stop": decision.stop,
                                               "target": signal.target,
                                               "reason": decision.reason},
                                     session=self.session, symbol=symbol)
                    self.alerts.send(f"[{symbol}] {decision.side.upper()} x{decision.qty} "
                                     f"({strat.name}) — {signal.reason}")
                    notes.append(f"{symbol}:{strat.name} ENTER")
                    break                      # one position per symbol per pass
                else:
                    self.journal.log("refused", {"symbol": symbol, "strategy": strat.name,
                                                 "reason": decision.reason,
                                                 "halt": decision.halt.value},
                                     session=self.session, symbol=symbol)
                    notes.append(f"{symbol}:{strat.name} refused({decision.reason[:40]})")

        return " | ".join(notes) or "idle"
