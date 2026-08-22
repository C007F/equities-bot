"""Replay a parameter set over historical bars.

This is what makes champion/challenger honest. Comparing a challenger on the
same trades the champion happened to take is circular - the challenger's whole
point is that it would have taken DIFFERENT trades. So we re-run both sets
over the same bars and compare what each would have done.

Deliberately simple and pessimistic:
  - one position per symbol at a time
  - entry and exit both pay spread + slippage
  - stop and target checked against the bar's low/high, stop wins ties
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import time

import pandas as pd

from eqbot.config import TunableParams
from eqbot.execution.costs import CostModel
from eqbot.regimes.classifier import Regime, classify
from eqbot.strategies.base import Strategy
from eqbot.strategies.mean_reversion import MeanReversionStrategy
from eqbot.strategies.momentum import CloseContinuation, OpeningRangeMomentum

log = logging.getLogger(__name__)


@dataclass
class SimTrade:
    symbol: str
    strategy: str
    regime: str
    side: str
    entry_px: float
    exit_px: float
    pnl: float
    costs: float
    mae: float
    mfe: float
    bars_held: int


@dataclass
class SimResult:
    trades: list[SimTrade] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.trades)

    @property
    def net(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def per_trade(self) -> float:
        return self.net / self.n if self.n else 0.0

    @property
    def win_rate(self) -> float:
        return sum(1 for t in self.trades if t.pnl > 0) / self.n if self.n else 0.0

    def summary(self) -> str:
        return (f"n={self.n} net={self.net:+.2f} per_trade={self.per_trade:+.4f} "
                f"win={self.win_rate:.0%}")


def _strategies(params: TunableParams, or_min: int, close_et: time) -> list[Strategy]:
    return [OpeningRangeMomentum(params, or_min, close_et),
            CloseContinuation(params, or_min, close_et),
            MeanReversionStrategy(params)]


def replay(sessions: dict[str, list[pd.DataFrame]], params: TunableParams,
           costs: CostModel, *, or_min: int = 30,
           close_et: time = time(15, 20), qty: int = 10,
           decision_bar: int = 30, stride: int = 1) -> SimResult:
    """sessions: {symbol: [one DataFrame per trading day, oldest first]}."""
    res = SimResult()
    strategies = _strategies(params, or_min, close_et)

    for symbol, days in sessions.items():
        for df in days:
            if df is None or len(df) < decision_bar + 20:
                continue
            call = classify(df.iloc[:decision_bar], params, or_min)
            if call.regime is Regime.NO_TRADE:
                continue

            # Session-level facts computed once; strategies read them from
            # attrs instead of rescanning the frame on every bar.
            df = df.copy()
            head = df.head(or_min)
            df.attrs["opening_range"] = (float(head["high"].max()), float(head["low"].min()))
            df.attrs["session_open"] = float(df["open"].iloc[0])

            pos = None
            # Every bar is checked for exits; only every `stride`-th bar is
            # evaluated for entries. Striding the exit check too let losers run
            # straight through their stops and made the numbers meaningless.
            for i in range(decision_bar, len(df)):
                bar = df.iloc[i]

                if pos is not None:
                    long = pos["side"] == "buy"
                    u_hi = (float(bar["high"]) - pos["entry"]) * qty if long else \
                           (pos["entry"] - float(bar["low"])) * qty
                    u_lo = (float(bar["low"]) - pos["entry"]) * qty if long else \
                           (pos["entry"] - float(bar["high"])) * qty
                    pos["mfe"] = max(pos["mfe"], u_hi)
                    pos["mae"] = min(pos["mae"], u_lo)

                    hit_stop = (float(bar["low"]) <= pos["stop"]) if long else \
                               (float(bar["high"]) >= pos["stop"])
                    hit_tgt = pos["target"] is not None and (
                        (float(bar["high"]) >= pos["target"]) if long
                        else (float(bar["low"]) <= pos["target"]))
                    last_bar = i == len(df) - 1
                    timed_out = (i - pos["i"]) >= params.max_hold_min

                    if hit_stop or hit_tgt or last_bar or timed_out:
                        raw = pos["stop"] if hit_stop else (
                            pos["target"] if hit_tgt else float(bar["close"]))
                        ex = costs.fill_price(raw, "sell" if long else "buy")
                        gross = (ex - pos["entry"]) * qty if long else (pos["entry"] - ex) * qty
                        c = costs.round_trip_cost(pos["entry"], qty)
                        res.trades.append(SimTrade(
                            symbol, pos["strategy"], call.regime.value, pos["side"],
                            pos["entry"], ex, gross - c, c, pos["mae"], pos["mfe"],
                            i - pos["i"]))
                        pos = None
                    continue

                if (i - decision_bar) % stride:
                    continue
                window = df.iloc[: i + 1]
                window.attrs = df.attrs
                now = window.index[-1].to_pydatetime()
                for st in strategies:
                    if not st.may_trade(call.regime):
                        continue
                    sig = st.evaluate(symbol, window, now)
                    if sig is None:
                        continue
                    entry = costs.fill_price(float(bar["close"]), sig.side)
                    pos = {"side": sig.side, "entry": entry, "stop": sig.stop,
                           "target": sig.target, "strategy": st.name,
                           "mae": 0.0, "mfe": 0.0, "i": i}
                    break
    return res
