"""Champion / challenger tuner. Runs after the close, never during a session.

Rules, in order of importance:

1. It can only write parameters listed in `bounds.BOUNDS`, clamped to range
   and to a maximum step. Anything else raises.
2. A challenger replaces the champion only after beating it on a rolling
   out-of-sample window by a margin, with a minimum trade count.
3. It has no reference to RiskLimits, position sizing, or the symbol list.
   Those are not in scope and there is no code path to them from here.

Scoring is expectancy penalised by drawdown risk, not raw P&L: a set that
makes the same money while sitting through twice the adverse excursion is
worse, and raw P&L cannot see that.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from eqbot.adaptive_tuner.bounds import BOUNDS
from eqbot.config import TunableParams

log = logging.getLogger(__name__)

MIN_TRADES = 30          # below this, any difference is noise
IMPROVE_MARGIN = 0.10    # challenger must beat champion by 10%


@dataclass
class Candidate:
    params: TunableParams
    score: float
    n: int


class Tuner:
    def __init__(self, params_path: Path) -> None:
        self.path = params_path

    # ------------------------------------------------------------ persistence
    def load(self) -> TunableParams:
        if not self.path.exists():
            return TunableParams()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.exception("params unreadable, falling back to defaults")
            return TunableParams()
        p = TunableParams()
        for k, v in (raw.get("champion") or {}).items():
            if k in BOUNDS:
                setattr(p, k, float(v))
        return p

    def save(self, champion: TunableParams, note: str) -> None:
        self.path.write_text(json.dumps({
            "champion": champion.as_dict(),
            "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": note,
        }, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- scoring
    @staticmethod
    def _score(trades: list[dict]) -> tuple[float, int]:
        """Expectancy per trade, penalised by mean adverse excursion.

        Two sets earning the same per trade are not equal if one of them holds
        through twice the heat: that one is closer to a stop-out on a slightly
        worse day, and its live results will diverge from its backtest first.
        MAE is the cheapest available proxy for that fragility.
        """
        closed = [t for t in trades if t.get("pnl") is not None]
        if not closed:
            return (0.0, 0)
        n = len(closed)
        net = sum(float(t["pnl"]) for t in closed) / n
        maes = [abs(float(t.get("mae") or 0.0)) for t in closed]
        heat = sum(maes) / n
        # A dollar earned per dollar of heat endured. The +1 keeps a zero-heat
        # sample from scoring infinitely well on a handful of clean trades.
        return (net / (1.0 + heat), n)

    # ----------------------------------------------------------- walk-forward
    @staticmethod
    def split(sessions: dict, holdout_frac: float = 0.4) -> tuple[dict, dict]:
        """Chronological split. Never random.

        Shuffling market days leaks the future into the fit: the same regime
        appears on both sides of the split and every parameter set looks
        robust. Oldest days fit, newest days judge.
        """
        fit: dict = {}
        hold: dict = {}
        for sym, days in sessions.items():
            if len(days) < 4:
                continue
            cut = max(2, int(len(days) * (1 - holdout_frac)))
            fit[sym], hold[sym] = days[:cut], days[cut:]
        return fit, hold

    # ---------------------------------------------------------------- propose
    def propose(self, champion: TunableParams, trades: list[dict]) -> TunableParams:
        """One clamped nudge per parameter, from recent evidence.

        Deliberately dumb: it moves a threshold in the direction the losing
        trades suggest, one max_step at a time. A smarter search is not
        obviously better here and is much easier to overfit.
        """
        challenger = replace(champion)
        losers = [t for t in trades if (t.get("pnl") or 0) < 0]
        if len(losers) < 5:
            return challenger

        # Losing while barely over the momentum bar -> ask for more move.
        mom_losers = [t for t in losers if t.get("strategy") == "momentum"]
        if len(mom_losers) >= 3:
            b = BOUNDS["momentum_threshold_bps"]
            challenger.momentum_threshold_bps = b.clamp(
                champion.momentum_threshold_bps, champion.momentum_threshold_bps + b.max_step)

        # Fading too early -> demand a further stretch before entering.
        mr_losers = [t for t in losers if t.get("strategy") == "mean_reversion"]
        if len(mr_losers) >= 3:
            b = BOUNDS["zscore_entry"]
            challenger.zscore_entry = b.clamp(
                champion.zscore_entry, champion.zscore_entry + b.max_step)
        return challenger

    # ---------------------------------------------------------------- promote
    def evaluate(self, params: TunableParams, sessions: dict, costs,
                 stride: int = 1) -> list[dict]:
        """Replay `params` over held-out sessions and return trade dicts.

        This is what makes the comparison out-of-sample: the challenger is
        scored on the trades IT would have taken, not on the champion's.
        """
        from eqbot.adaptive_tuner.backtest import replay
        res = replay(sessions, params, costs, stride=stride)
        return [{"pnl": t.pnl, "costs": t.costs, "mae": t.mae, "mfe": t.mfe,
                 "strategy": t.strategy} for t in res.trades]

    def promote(self, champion: TunableParams, challenger: TunableParams,
                champ_trades: list[dict], chall_trades: list[dict]) -> tuple[TunableParams, str]:
        """Return (winner, explanation). Ties keep the champion."""
        cs, cn = self._score(champ_trades)
        hs, hn = self._score(chall_trades)
        if hn < MIN_TRADES:
            return champion, f"challenger has {hn} trades, needs {MIN_TRADES}"
        if champion.as_dict() == challenger.as_dict():
            return champion, "challenger is identical to the champion"
        if hs <= cs * (1 + IMPROVE_MARGIN) if cs > 0 else hs <= cs + abs(cs) * IMPROVE_MARGIN:
            return champion, f"challenger {hs:.4f} did not beat {cs:.4f} by {IMPROVE_MARGIN:.0%}"
        changed = {k: (getattr(champion, k), v) for k, v in challenger.as_dict().items()
                   if getattr(champion, k) != v}
        return challenger, f"promoted on {hn} trades ({hs:.4f} vs {cs:.4f}): {changed}"

    # ------------------------------------------------------------------ guard
    @staticmethod
    def assert_safe(params: TunableParams) -> None:
        """Refuse anything outside the closed set or its bounds."""
        for k, v in params.as_dict().items():
            if k not in BOUNDS:
                raise ValueError(f"{k} is not a tunable parameter")
            b = BOUNDS[k]
            if not (b.lo <= v <= b.hi):
                raise ValueError(f"{k}={v} outside [{b.lo}, {b.hi}]")
