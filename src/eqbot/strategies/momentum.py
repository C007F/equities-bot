"""Strategy A - intraday momentum / continuation.

Two independent legs, reported as separate strategy names so the journal can
score them apart. Folding them into one signal meant a bad opening-range day
contaminated the close-continuation record and the tuner could not tell which
threshold to move.

  orb   - opening-range continuation, gated on relative volume. Unfiltered ORB
          is close to a coin flip; the volume gate is the strategy.
  close - the first-30-min -> last-30-min effect: days that trend early tend
          to resume into the close.
"""
from __future__ import annotations

import logging
from datetime import datetime, time

import pandas as pd

from eqbot.features.core import atr, move_bps, opening_range, relative_volume, stop_atr
from eqbot.regimes.classifier import Regime
from eqbot.strategies.base import Signal, Strategy

log = logging.getLogger(__name__)


class _MomentumBase(Strategy):
    allowed_regimes = (Regime.TREND,)

    def __init__(self, params, opening_range_min: int = 30,
                 closing_window_et: time = time(15, 20)) -> None:
        super().__init__(params)
        self.opening_range_min = opening_range_min
        self.closing_window_et = closing_window_et

    # Rolling features need ~30 bars; recomputing over a whole session at every
    # bar made the backtest O(n^2). Cap the window and carry the session-level
    # facts (opening range, session open) separately.
    FEATURE_BARS = 60

    def _context(self, df: pd.DataFrame):
        """Shared reads. Returns None when the frame cannot support a decision."""
        if len(df) < self.opening_range_min + 5:
            return None
        hi, lo = getattr(df, "attrs", {}).get("opening_range", (None, None))
        if hi is None:
            hi, lo = opening_range(df, self.opening_range_min)
        open_px = df.attrs.get("session_open") if hasattr(df, "attrs") else None
        if open_px is None:
            open_px = float(df["open"].iloc[0]) if "open" in df else float(df["close"].iloc[0])

        tail = df.iloc[-self.FEATURE_BARS:] if len(df) > self.FEATURE_BARS else df
        rvol = float(relative_volume(tail).iloc[-1])
        # Stops are sized off 5-minute ATR; 1-minute ATR is inside the spread.
        a = stop_atr(df)
        last = float(tail["close"].iloc[-1])
        if pd.isna(rvol) or pd.isna(a) or a <= 0:
            return None
        return dict(rvol=rvol, atr=a, last=last, hi=hi, lo=lo,
                    drift=move_bps(open_px, last))


class OpeningRangeMomentum(_MomentumBase):
    """Leg 1: continuation through the opening range, on volume."""

    name = "momentum_orb"

    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        c = self._context(df)
        if c is None or c["rvol"] < self.params.momentum_min_rvol:
            return None
        # After the close window the other leg owns the decision.
        if now.time() >= self.closing_window_et:
            return None
        # The opening-range effect lives near the open. Firing at 14:00 off a
        # range set at 10:00 is not the same trade and the backtest showed it
        # losing on every instance.
        if len(df) > self.opening_range_min + self.params.orb_window_min:
            return None

        buf = self.params.or_breakout_buffer_bps
        up = move_bps(c["hi"], c["last"])
        dn = move_bps(c["lo"], c["last"])
        strength = min(1.0, c["rvol"] / 2.0)

        risk = self.params.stop_atr_mult * c["atr"]
        reward = self.params.target_r_mult * risk
        if up >= buf:
            return Signal(symbol, "buy",
                          f"ORB +{up:.0f}bps over the range, rvol {c['rvol']:.1f}",
                          stop=c["last"] - risk, target=c["last"] + reward,
                          strength=strength)
        if dn <= -buf:
            return Signal(symbol, "sell",
                          f"ORB {dn:.0f}bps under the range, rvol {c['rvol']:.1f}",
                          stop=c["last"] + risk, target=c["last"] - reward,
                          strength=strength)
        return None


class CloseContinuation(_MomentumBase):
    """Leg 2: ride the day's established direction into the bell."""

    name = "momentum_close"

    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        if self.params.enable_close_leg < 0.5:
            return None
        if now.time() < self.closing_window_et:
            return None
        c = self._context(df)
        if c is None or c["rvol"] < self.params.momentum_min_rvol:
            return None
        if abs(c["drift"]) < self.params.momentum_threshold_bps:
            return None

        strength = min(1.0, abs(c["drift"]) / (2.0 * self.params.momentum_threshold_bps))
        risk = self.params.stop_atr_mult * c["atr"]
        # No target. The thesis is "the day's direction persists into the
        # bell", so the exit is the bell - force_flat_et handles it. Giving it
        # a 2R target it had ~35 minutes to reach meant it almost always
        # stopped out or timed out instead: 20% win rate, -$9 a trade.
        side = "buy" if c["drift"] > 0 else "sell"
        stop = c["last"] - risk if side == "buy" else c["last"] + risk
        return Signal(symbol, side,
                      f"close continuation, day {c['drift']:+.0f}bps, rvol {c['rvol']:.1f}",
                      stop=stop, target=None, strength=strength)


# Back-compat for anything still importing the merged class.
MomentumStrategy = OpeningRangeMomentum
