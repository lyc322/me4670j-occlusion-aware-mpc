"""Tests for D1 (adaptive commit variant of C).

D1 changes three things relative to C, each switchable:
  * a true stop is allowed (``min_vcap = 0``);
  * only a target *ahead* on the route blocks the commit (``directional_block``);
  * a target closing from behind can force a commit (``escape_commit``).
The lateral ``yield_offset`` was implemented, tested and left off by default (see the
report); it is covered by a smoke test so the code path does not rot.
"""
import unittest

import numpy as np

from configs import load_all
from experiments import scenarios
from perception.occlusion import OcclusionAnalysis
from planning.risk_model import RiskModel
from simulation.simulator import ClosedLoopSimulator
from simulation.world import World


class TestTrueStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()

    def test_default_floor_is_not_zero(self):
        risk = RiskModel(self.cfg["risk"], self.cfg["robot"])
        self.assertGreater(risk.min_vcap, 0.0)
        self.assertAlmostEqual(risk.braking_speed_cap(0.0), risk.min_vcap, places=6)

    def test_profile_can_lower_the_floor_to_zero(self):
        sim = ClosedLoopSimulator(scenarios.get("corner"), method="D", seed=0)
        self.assertEqual(sim.risk.min_vcap, 0.0)
        self.assertAlmostEqual(sim.risk.braking_speed_cap(-1.0), 0.0, places=6)


class TestEscapeCommit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()

    def _envelope(self, pose, blocked, escape):
        risk = RiskModel(self.cfg["risk"], self.cfg["robot"])     # fresh commit state
        world = World(scenarios.get("corner").map_overrides(), 0.17, 0.25)
        analysis = OcclusionAnalysis(world, self.cfg["perception"]["occlusion"])
        analysis.analyse(np.asarray(pose, dtype=float)[:2], risk.v_hidden,
                         risk.horizon, risk.reach_steps)
        predicted = np.tile(np.asarray(pose, dtype=float)[:2, None], (1, 21))
        return risk.speed_envelope(analysis, predicted, 0.05, 0.1, 20,
                                   now=10.0, blocked=blocked, escape=escape)

    def test_blocked_prevents_the_commit(self):
        env = self._envelope((6.7, 2.8), blocked=True, escape=False)
        self.assertFalse(env["committed"])
        self.assertLess(env["cap"].max(), 0.6)

    def test_escape_overrides_the_block(self):
        env = self._envelope((6.7, 2.8), blocked=True, escape=True)
        self.assertTrue(env["committed"])
        self.assertGreater(env["cap"].max(), 0.5)

    def test_open_hold_still_commits(self):
        env = self._envelope((6.7, 2.8), blocked=False, escape=False)
        self.assertTrue(env["committed"])


class TestProfiles(unittest.TestCase):
    def test_d_profile_flags(self):
        sim = ClosedLoopSimulator(scenarios.get("blind_wall1"), method="D", seed=0)
        self.assertTrue(sim.profile["directional_block"])
        self.assertEqual(sim.profile["min_vcap"], 0.0)
        self.assertFalse(bool(sim.profile.get("yield_offset", False)))

    def test_c_profile_unchanged(self):
        sim = ClosedLoopSimulator(scenarios.get("blind_wall1"), method="C", seed=0)
        self.assertFalse(bool(sim.profile.get("directional_block", False)))
        self.assertEqual(sim.risk.min_vcap, test_default_floor())


def test_default_floor():
    return load_all()["risk"]["min_vcap"]


class TestDOnTheKnownFailure(unittest.TestCase):
    """Regression: on the traced failure instance D docks where C collides."""

    def test_d_fixes_blind_wall1_fast_instance(self):
        scenario = scenarios.get("blind_wall1_fast").with_instance(1)
        c = ClosedLoopSimulator(scenario, method="C", seed=0).run()
        d = ClosedLoopSimulator(scenario, method="D", seed=0).run()
        self.assertEqual(c["status"], "collision")
        self.assertEqual(d["status"], "docked")
        self.assertGreater(d["min_clear_target"], 0.2)


if __name__ == "__main__":
    unittest.main()
