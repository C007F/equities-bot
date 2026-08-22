"""Cost model. Applied to every simulated fill so paper P&L is not fiction.

Half the spread on entry and again on exit, plus slippage that scales with
size. Paper accounts fill at the midpoint far too kindly; without this the
journal teaches the tuner that overtrading is free.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    spread_bps: float
    slippage_bps: float

    def fill_price(self, mid: float, side: str, qty: int = 1) -> float:
        """Adverse fill: you cross half the spread and give up slippage."""
        edge = (self.spread_bps / 2.0 + self.slippage_bps) / 10_000.0
        return mid * (1 + edge) if side == "buy" else mid * (1 - edge)

    def round_trip_cost(self, price: float, qty: int) -> float:
        return 2.0 * qty * price * (self.spread_bps / 2.0 + self.slippage_bps) / 10_000.0
