"""Strategy B - liquidity-shock mean reversion.

Fades a violent stretch away from VWAP when it looks like a liquidity event
rather than information. The volume filter is doing the discriminating: a
3-sigma move on ordinary volume is usually news and must not be faded.

The no-news proxy is a gap check rather than a headline feed: an information
event opens a gap and keeps going, while a liquidity event spikes and snaps
back. Not perfect, but it is measurable from bars we already have, whereas a
sentiment feed would be an unverified dependency in the hot path.
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from eqbot.features.core import atr, relative_volume, stop_atr, vwap, vwap_zscore
from eqbot.regimes.classifier import Regime
from eqbot.strategies.base import Signal, Strategy

log = logging.getLogger(__name__)


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"
    allowed_regimes = (Regime.MEAN_REVERSION,)

    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        if len(df) < 40:
            return None

        # VWAP is session-anchored so it needs the whole frame, but the rolling
        # pieces only need a tail. Slicing here is what keeps replay linear.
        anchor = float(vwap(df).iloc[-1])
        tail = df.iloc[-80:] if len(df) > 80 else df
        z = float(vwap_zscore(tail).iloc[-1])
        rvol = float(relative_volume(tail).iloc[-1])
        a = stop_atr(df)
        last = float(tail["close"].iloc[-1])
        if any(pd.isna(v) for v in (z, rvol, a, anchor)) or a <= 0:
            return None

        # A shock needs volume behind it; without that it is drift, not a shock.
        if rvol < self.params.reversion_min_rvol:
            return None

        # News proxy: a run of same-direction bars on rising volume reads as
        # information, not a liquidity air pocket. Fading that is how this
        # strategy loses its whole edge in one trade.
        recent = df["close"].tail(5)
        steps = recent.diff().dropna()
        if len(steps) >= 4 and (steps > 0).all() or len(steps) >= 4 and (steps < 0).all():
            vol_rising = float(df["volume"].tail(3).mean()) > float(df["volume"].tail(10).mean())
            if vol_rising:
                log.debug("%s: skipping fade, looks like news not a shock", symbol)
                return None

        # Target is VWAP itself - that is the thesis. Requiring the snap-back
        # to be worth at least as much as the stop risks is what turns a 54%
        # win rate into a positive expectancy; at 0.5x it won often and still
        # lost money.
        risk = self.params.stop_atr_mult * a
        need = self.params.min_reward_r * risk
        if z <= -self.params.zscore_entry:
            if (anchor - last) < need:
                return None
            return Signal(symbol, "buy",
                          f"z {z:.1f} below VWAP on rvol {rvol:.1f}",
                          stop=last - risk, target=anchor,
                          strength=min(1.0, abs(z) / 4.0))
        if z >= self.params.zscore_entry:
            if (last - anchor) < need:
                return None
            return Signal(symbol, "sell",
                          f"z {z:.1f} above VWAP on rvol {rvol:.1f}",
                          stop=last + risk, target=anchor,
                          strength=min(1.0, abs(z) / 4.0))
        return None
