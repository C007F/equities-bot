"""Regime classifier - decides what, if anything, may trade today.

Runs once, shortly after the open (REGIME_DECISION_ET), on the session so far.
The decision is sticky for the day: re-classifying intraday lets a strategy
that is losing argue for a regime in which it would be allowed to keep going.

v1 is deliberately crude and rule-based. It is a placeholder in ambition, not
in safety: when it cannot tell, it returns NO_TRADE.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

import pandas as pd

from eqbot.config import TunableParams
from eqbot.features.core import adx, atr_pct, move_bps, opening_range, relative_volume

log = logging.getLogger(__name__)


class Regime(str, Enum):
    TREND = "trend"                 # Strategy A only
    MEAN_REVERSION = "mean_rev"     # Strategy B only
    NO_TRADE = "no_trade"           # neither


@dataclass(frozen=True)
class RegimeCall:
    regime: Regime
    reason: str
    features: dict[str, float]

    @property
    def tradeable(self) -> bool:
        return self.regime is not Regime.NO_TRADE


def classify(df: pd.DataFrame, params: TunableParams,
             opening_range_min: int = 30) -> RegimeCall:
    """Classify the session from bars up to the decision time.

    df: minute bars for ONE symbol, this session only, oldest first.
    """
    if df is None or len(df) < max(20, opening_range_min):
        return RegimeCall(Regime.NO_TRADE, "not enough bars yet", {})

    a = float(adx(df).iloc[-1])
    vol = float(atr_pct(df).iloc[-1])
    rvol = float(relative_volume(df).iloc[-1])
    hi, lo = opening_range(df, opening_range_min)
    last = float(df["close"].iloc[-1])
    open_px = float(df["open"].iloc[0]) if "open" in df else float(df["close"].iloc[0])
    drift = move_bps(open_px, last)
    or_width = move_bps(lo, hi) if lo else 0.0

    feats = {"adx": a, "atr_pct": vol, "rvol": rvol,
             "drift_bps": drift, "or_width_bps": or_width}

    # Chaotic / event days first: nothing else is worth evaluating.
    if vol > params.chop_atr_pct_max:
        return RegimeCall(Regime.NO_TRADE,
                          f"ATR {vol:.2f}% over chop cap {params.chop_atr_pct_max}%", feats)
    if pd.isna(a):
        return RegimeCall(Regime.NO_TRADE, "ADX unavailable", feats)

    if a >= params.trend_adx_min and abs(drift) >= params.momentum_threshold_bps:
        return RegimeCall(Regime.TREND,
                          f"ADX {a:.0f} with {drift:+.0f} bps drift off the open", feats)

    if a < params.trend_adx_min and abs(drift) < params.momentum_threshold_bps:
        return RegimeCall(Regime.MEAN_REVERSION,
                          f"ADX {a:.0f}, drift {drift:+.0f} bps - rangebound", feats)

    # Mixed signals. Sitting out is a position.
    return RegimeCall(Regime.NO_TRADE,
                      f"mixed: ADX {a:.0f}, drift {drift:+.0f} bps", feats)
