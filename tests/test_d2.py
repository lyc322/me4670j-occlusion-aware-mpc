"""Tests for D2: reachability-driven risk and the pre-observation (peek) behaviour."""
import unittest

import numpy as np

from configs import load_all
from experiments import scenarios
from perception.occlusion import OcclusionAnalysis
from planning.risk_model import RiskModel, aperture_width
from simulation.simulator import ClosedLoopSimulator
from simulation.world import World


class TestApertureWidth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(scenarios.get("general_door").map_overrides(), 0.17, 0.25)

    def test_a_doorway_is_narrow(self):
        # the doorway of general_door spans y = 3.2 .. 4.8 at x = 3.0 .. 3.4
        width = aperture_width(self.world, (3.2, 4.0), (1.0, 0.0), half_span=3.0,
                               radius=0.19)
        self.assertLess(width, self.cfg["risk"]["narrow_aperture"] + 0.2)
        self.assertGreater(width, 1.0)

    def test_open_room_is_wide(self):
        width = aperture_width(self.world, (6.0, 2.0), (1.0, 0.0), half_span=3.0,
                               radius=0.19)
        self.assertGreater(width, self.cfg["risk"]["narrow_aperture"])

    def test_degenerate_tangent_is_safe(self):
        self.assertEqual(aperture_width(self.world, (5.0, 2.0), (0.0, 0.0)), 0.0)


class TestReachDistances(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.risk = RiskModel(cls.cfg["risk"], cls.cfg["robot"])

    def _analysis(self, pose):
        world = World(scenarios.get("general_door").map_overrides(), 0.17, 0.25)
        analysis = OcclusionAnalysis(world, self.cfg["perception"]["occlusion"])
        analysis.analyse(np.asarray(pose, dtype=float)[:2], self.risk.v_hidden,
                         self.risk.horizon, self.risk.reach_steps)
        return analysis

    def test_distance_shrinks_with_time(self):
        analysis = self._analysis((5.6, 4.0))
        pred = np.tile(np.array([[5.6], [4.0]]), (1, 21))
        dists = self.risk.reach_distances(analysis, pred)
        # the set grows with time, so a fixed point gets no further away
        self.assertTrue(np.all(np.diff(dists) <= 1e-6))
        self.assertTrue(np.all(np.isfinite(dists)))

    def test_reach_mode_caps_like_shadow_mode_near_a_blind_zone(self):
        analysis = self._analysis((5.6, 4.0))
        pred = np.tile(np.array([[5.6], [4.0]]), (1, 21))
        env = self.risk.speed_envelope(analysis, pred, 0.5, 0.1, 20, now=1.0,
                                       risk_mode="reach")
        self.assertIn("clearance_used", env)
        self.assertLessEqual(env["cap"].max(), self.risk.v_max + 1e-9)


class TestPeekBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()

    def _envelope(self, now, peek_time, narrow=True):
        risk = RiskModel(self.cfg["risk"], self.cfg["robot"])
        world = World(scenarios.get("corner").map_overrides(), 0.17, 0.25)
        analysis = OcclusionAnalysis(world, self.cfg["perception"]["occlusion"])
        analysis.analyse(np.array([6.7, 2.8]), risk.v_hidden, risk.horizon,
                         risk.reach_steps)
        pred = np.tile(np.array([[6.7], [2.8]]), (1, 21))
        hold = risk.narrow_hold_margin if narrow else None
        return risk, risk.speed_envelope(analysis, pred, 0.05, 0.1, 20, now=now,
                                         risk_mode="shadow", hold_margin=hold,
                                         peek_time=peek_time if narrow else 0.0)

    def test_no_commit_during_the_peek(self):
        _, env = self._envelope(now=1.0, peek_time=0.8)
        self.assertFalse(env["committed"])
        self.assertGreater(env["peek_left"], 0.0)

    def test_commit_after_the_peek(self):
        # second call after the look: the timer is on the same model instance
        risk, env1 = self._envelope(now=1.0, peek_time=0.8)
        self.assertFalse(env1["committed"])
        # emulate the same model at t = 1.9 with the same capped state
        risk._capped_since = 1.0
        world = World(scenarios.get("corner").map_overrides(), 0.17, 0.25)
        analysis = OcclusionAnalysis(world, self.cfg["perception"]["occlusion"])
        analysis.analyse(np.array([6.7, 2.8]), risk.v_hidden, risk.horizon,
                         risk.reach_steps)
        pred = np.tile(np.array([[6.7], [2.8]]), (1, 21))
        env2 = risk.speed_envelope(analysis, pred, 0.05, 0.1, 20, now=1.9,
                                   risk_mode="shadow",
                                   hold_margin=risk.narrow_hold_margin, peek_time=0.8)
        self.assertTrue(env2["committed"])

    def test_wide_opening_commits_immediately(self):
        _, env = self._envelope(now=1.0, peek_time=0.8, narrow=False)
        self.assertTrue(env["committed"])


class TestProfileE(unittest.TestCase):
    def test_flags(self):
        sim = ClosedLoopSimulator(scenarios.get("general_door"), method="E", seed=0)
        self.assertTrue(sim.profile["reach_risk"])
        self.assertTrue(sim.profile["peek"])
        self.assertEqual(sim.risk.min_vcap, 0.0)

    def test_c_and_d_are_untouched(self):
        for method in ("C", "D"):
            sim = ClosedLoopSimulator(scenarios.get("general_door"), method=method, seed=0)
            self.assertFalse(bool(sim.profile.get("reach_risk", False)))
            self.assertFalse(bool(sim.profile.get("peek", False)))


if __name__ == "__main__":
    unittest.main()
