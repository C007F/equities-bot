"""Strategy B - liquidity-shock mean reversion.

Fades a violent stretch away from VWAP when it looks like a liquidity event
rather than information. The volume filter is doing the discriminating: a
3-sigma move on ordinary volume is usually news and must not be faded.

TODO: the no-news filter is a stub. Until it is real this strategy will
      occasionally catch a knife on a headline - see risk/calendar.py.
"""
from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from eqbot.features.core import atr, relative_volume, vwap, vwap_zscore
from eqbot.regimes.classifier import Regime
from eqbot.strategies.base import Signal, Strategy

log = logging.getLogger(__name__)


class MeanReversionStrategy(Strategy):
    name = "mean_reversion"
    allowed_regimes = (Regime.MEAN_REVERSION,)

    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        if len(df) < 40:
            return None

        z = float(vwap_zscore(df).iloc[-1])
        rvol = float(relative_volume(df).iloc[-1])
        a = float(atr(df).iloc[-1])
        anchor = float(vwap(df).iloc[-1])
        last = float(df["close"].iloc[-1])
        if any(pd.isna(v) for v in (z, rvol, a, anchor)) or a <= 0:
            return None

        # A shock needs volume behind it; without that it is drift, not a shock.
        if rvol < self.params.reversion_min_rvol:
            return None

        if z <= -self.params.zscore_entry:
            return Signal(symbol, "buy",
                          f"z {z:.1f} below VWAP on rvol {rvol:.1f}",
                          stop=last - 1.5 * a, target=anchor,
                          strength=min(1.0, abs(z) / 4.0))
        if z >= self.params.zscore_entry:
            return Signal(symbol, "sell",
                          f"z {z:.1f} above VWAP on rvol {rvol:.1f}",
                          stop=last + 1.5 * a, target=anchor,
                          strength=min(1.0, abs(z) / 4.0))
        return None
