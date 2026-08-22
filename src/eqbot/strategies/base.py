"""Strategy contract.

A strategy proposes; it never sizes, never places, and never overrides risk.
`Signal.stop` is required - the risk manager sizes from the stop distance, so
a strategy that will not name its invalidation cannot trade.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

import pandas as pd

from eqbot.config import TunableParams
from eqbot.regimes.classifier import Regime

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Signal:
    symbol: str
    side: Side
    reason: str
    stop: float                 # price where the idea is wrong
    target: float | None = None
    strength: float = 1.0       # 0..1, scales size within risk limits

    def risk_per_share(self, entry: float) -> float:
        return abs(entry - self.stop)


class Strategy(ABC):
    name: str = "base"
    allowed_regimes: tuple[Regime, ...] = ()

    def __init__(self, params: TunableParams) -> None:
        self.params = params

    def may_trade(self, regime: Regime) -> bool:
        return regime in self.allowed_regimes

    @abstractmethod
    def evaluate(self, symbol: str, df: pd.DataFrame, now: datetime) -> Signal | None:
        """Return a Signal or None. Must be side-effect free."""
