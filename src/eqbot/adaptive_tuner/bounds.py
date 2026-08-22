"""Bounds for every tunable parameter. The tuner cannot write outside these.

Two properties matter more than the numbers themselves:

1. The set is CLOSED. A parameter absent from this table is not tunable, so
   adding a knob is a deliberate act, not a side effect.
2. Every range is tight. The tuner is meant to nudge a threshold, not to
   search a space - anything that needs a wide search needs a human.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Bound:
    lo: float
    hi: float
    max_step: float          # largest single change per tuning run

    def clamp(self, current: float, proposed: float) -> float:
        step = max(-self.max_step, min(self.max_step, proposed - current))
        return max(self.lo, min(self.hi, current + step))


BOUNDS: dict[str, Bound] = {
    "momentum_threshold_bps": Bound(10.0, 60.0, 5.0),
    "or_breakout_buffer_bps": Bound(2.0, 20.0, 2.0),
    "momentum_min_rvol":      Bound(1.0, 2.5, 0.1),
    "zscore_entry":           Bound(1.5, 3.5, 0.2),
    "zscore_exit":            Bound(0.0, 1.5, 0.1),
    "reversion_min_rvol":     Bound(1.0, 3.0, 0.1),
    "trend_adx_min":          Bound(15.0, 35.0, 2.0),
    "chop_atr_pct_max":       Bound(0.15, 0.80, 0.05),
}


def is_tunable(name: str) -> bool:
    return name in BOUNDS
