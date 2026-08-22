"""Strategy A - intraday momentum / continuation.

Two legs, both well documented in the intraday literature:

1. Opening-range continuation, filtered by relative volume. An unfiltered ORB
   is close to a coin flip; the volume gate is what makes it a strategy.
2. The first-30-min -> last-30-min effect: days that trend early tend to
   resume into the close.

TODO: separate the two legs into their own signals so the journal can score
      them independently - right now a bad ORB day contaminates the close leg.
"""
from __future__ import annotations

import logging
from datetime import datetime, time

import pandas as pd

from eqbot.features.core import atr, move_bps, opening_range, relative_volume
from eqbot.regimes.classifier import Regime
from eqbot.strategies.base import Signal, Strategy

log = logging.getLogger(__name__)


class MomentumStrategy(Strategy):
    name = "momentum"
    allowed_regimes = (Regime.TREND,)

    def __init__(self, params, opening_range_min: int = 30,
                 closing_window_et: time = time(15, 20)) -> None:
        super().__init__(params)
        self.opening_range_min = opening_range_min
        self.closing_window_et = closing_window_et

    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        if len(df) < self.opening_range_min + 5:
            return None

        rvol = float(relative_volume(df).iloc[-1])
        if pd.isna(rvol) or rvol < self.params.momentum_min_rvol:
            return None

        hi, lo = opening_range(df, self.opening_range_min)
        last = float(df["close"].iloc[-1])
        a = float(atr(df).iloc[-1])
        if pd.isna(a) or a <= 0:
            return None

        buf = self.params.or_breakout_buffer_bps
        above = move_bps(hi, last) >= buf
        below = move_bps(lo, last) <= -buf

        # Leg 2: into the close, follow the day's established direction.
        in_close = now.time() >= self.closing_window_et
        open_px = float(df["open"].iloc[0]) if "open" in df else float(df["close"].iloc[0])
        drift = move_bps(open_px, last)
        strong = abs(drift) >= self.params.momentum_threshold_bps

        if above and (not in_close or drift > 0) and strong:
            return Signal(symbol, "buy",
                          f"OR break +{move_bps(hi, last):.0f}bps, rvol {rvol:.1f}, "
                          f"drift {drift:+.0f}bps",
                          stop=last - 1.2 * a, target=last + 2.0 * a,
                          strength=min(1.0, rvol / 2.0))
        if below and (not in_close or drift < 0) and strong:
            return Signal(symbol, "sell",
                          f"OR break {move_bps(lo, last):.0f}bps, rvol {rvol:.1f}, "
                          f"drift {drift:+.0f}bps",
                          stop=last + 1.2 * a, target=last - 2.0 * a,
                          strength=min(1.0, rvol / 2.0))
        return None
