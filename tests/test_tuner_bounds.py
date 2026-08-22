import unittest
from pathlib import Path
import tempfile

from eqbot.adaptive_tuner.bounds import BOUNDS, is_tunable
from eqbot.adaptive_tuner.tuner import Tuner
from eqbot.config import RiskLimits, TunableParams


class TunerSafety(unittest.TestCase):
    def setUp(self):
        self.t = Tuner(Path(tempfile.mkdtemp()) / "params.json")

    def test_risk_fields_are_not_tunable(self):
        for f in RiskLimits.__dataclass_fields__:
            self.assertFalse(is_tunable(f), f"{f} must never be tunable")

    def test_every_tunable_has_bounds(self):
        for k in TunableParams().as_dict():
            self.assertIn(k, BOUNDS, f"{k} has no bound")

    def test_clamp_respects_range_and_step(self):
        b = BOUNDS["zscore_entry"]
        self.assertEqual(b.clamp(2.2, 99.0), 2.2 + b.max_step)   # step-limited
        self.assertEqual(b.clamp(3.4, 99.0), b.hi)               # range-limited
        self.assertEqual(b.clamp(1.6, -99.0), b.lo)

    def test_assert_safe_rejects_out_of_bounds(self):
        p = TunableParams()
        p.zscore_entry = 99.0
        with self.assertRaises(ValueError):
            self.t.assert_safe(p)

    def test_challenger_needs_minimum_trades(self):
        champ = TunableParams()
        chall = TunableParams()
        chall.zscore_entry = 2.4
        winner, why = self.t.promote(champ, chall, [{"pnl": 1.0}] * 40, [{"pnl": 9.0}] * 5)
        self.assertIs(winner, champ)
        self.assertIn("needs", why)

    def test_challenger_must_beat_by_margin(self):
        champ, chall = TunableParams(), TunableParams()
        winner, why = self.t.promote(champ, chall, [{"pnl": 1.0}] * 40, [{"pnl": 1.05}] * 40)
        self.assertIs(winner, champ)

    def test_proposals_stay_in_bounds(self):
        champ = TunableParams()
        losers = [{"strategy": "momentum", "pnl": -5}] * 5 + \
                 [{"strategy": "mean_reversion", "pnl": -5}] * 5
        p = champ
        for _ in range(50):                      # repeated nudges must not escape
            p = self.t.propose(p, losers)
            self.t.assert_safe(p)
