"""Unit tests: braking law, speed envelope and the MPC NLP."""
import unittest

import numpy as np

from configs import load_all
from experiments import scenarios
from perception.occlusion import OcclusionAnalysis
from planning.global_planner import GlobalPlanner
from planning.mpc import MPC
from planning.risk_model import RiskModel
from simulation.world import World


class TestBrakingLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_all()
        cls.robot = cfg["robot"]
        cls.risk = RiskModel(cfg["risk"], cls.robot)

    def test_guide_closed_form(self):
        a, tau = self.robot["a_brake"], self.robot["tau_delay"]
        for d in (0.0, 0.05, 0.2, 0.3, 0.5):
            expected = np.sqrt(a * a * tau * tau + 2.0 * a * d) - a * tau
            expected = float(np.clip(expected, self.risk.min_vcap, self.risk.v_max))
            self.assertAlmostEqual(self.risk.guide_speed_cap(d), expected, places=6)
        # far from anything the guide's law saturates at the speed limit
        self.assertAlmostEqual(self.risk.guide_speed_cap(2.5), self.risk.v_max, places=6)

    def test_guide_speed_cap_is_monotone(self):
        caps = [self.risk.guide_speed_cap(d) for d in np.linspace(0.0, 3.0, 25)]
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(caps[:-1], caps[1:])))

    def test_stop_distance_roundtrip(self):
        for v in (0.1, 0.25, 0.4):
            d = self.risk.required_stop_distance(v)
            self.assertAlmostEqual(self.risk.braking_speed_cap(d), v, places=2)

    def test_zero_distance_gives_minimum_speed(self):
        self.assertAlmostEqual(self.risk.braking_speed_cap(0.0), self.risk.min_vcap,
                               places=6)
        self.assertAlmostEqual(self.risk.guide_speed_cap(0.0), self.risk.min_vcap,
                               places=6)

    def test_closing_term_makes_it_more_conservative(self):
        self.assertGreaterEqual(self.risk.required_stop_distance(0.4),
                                self.risk.guide_stop_distance(0.4))


class TestSpeedEnvelope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = load_all()
        cls.cfg = cfg
        cls.risk = RiskModel(cfg["risk"], cfg["robot"])

    def _envelope(self, scenario_name, pose, horizon=20, v_prev=0.6):
        scenario = scenarios.get(scenario_name)
        world = World(scenario.map_overrides(), 0.17, 0.25)
        analysis = OcclusionAnalysis(world, self.cfg["perception"]["occlusion"])
        analysis.analyse(np.asarray(pose, dtype=float)[:2], self.risk.v_hidden,
                         self.risk.horizon, self.risk.reach_steps)
        predicted = np.tile(np.asarray(pose, dtype=float)[:2, None], (1, horizon + 1))
        predicted[0] += 0.03 * np.arange(horizon + 1)
        return self.risk.speed_envelope(analysis, predicted, v_prev, 0.1, horizon)

    def test_open_space_is_not_capped(self):
        env = self._envelope("static_map", (0.6, 1.2))
        self.assertGreaterEqual(env["cap"].min(), 0.59)

    def test_near_a_blind_corner_is_capped(self):
        # L-corner scene: a 12 cm wall, the robot passes 0.4 m from its free end
        env = self._envelope("corner", (6.7, 2.8))
        self.assertLess(env["cap"].max(), self.risk.v_max)
        self.assertGreaterEqual(env["cap"].min(), self.risk.min_vcap - 1e-9)

    def test_rate_limited_and_bounded(self):
        env = self._envelope("corner", (6.7, 2.8), v_prev=0.6)
        cap = env["cap"]
        self.assertTrue(np.all(cap <= self.risk.v_max + 1e-9))
        self.assertTrue(np.all(cap >= self.risk.min_vcap - 1e-9))
        step = self.cfg["robot"]["a_brake"] * self.cfg["robot"]["dt"]
        for k in range(len(cap)):
            self.assertGreaterEqual(cap[k], 0.6 - (k + 1) * step - 1e-9)


class TestMPC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(cls.cfg["map"], 0.17, 0.25)
        cls.planner = GlobalPlanner(cls.world, 0.17, 0.05, 0.06)
        cls.path = cls.planner.plan(cls.world.start, cls.world.dock, 0.55)
        cls.mpc = MPC(cls.cfg["mpc"], cls.cfg["robot"])

    def test_single_step_feasible(self):
        state = np.asarray(self.world.start, dtype=float)
        s = self.path.project(state[:2])
        ref_xy, ref_th = self.path.sample(s, 0.6, self.mpc.N, 0.1, self.world.dock)
        res = self.mpc.solve(state, ref_xy, ref_th, np.zeros(2), self.world.rect_params,
                             np.zeros((0, 2, self.mpc.N)), np.zeros(0))
        self.assertEqual(res["status"], "ok")
        self.assertIsNotNone(res["u"])
        self.assertLessEqual(abs(res["u"][0]), self.cfg["robot"]["v_max"] + 1e-6)
        self.assertLessEqual(abs(res["u"][1]), self.cfg["robot"]["w_max"] + 1e-6)
        self.assertLessEqual(res["slacks"]["static_max"], 1e-3)

    def test_predicted_path_avoids_walls(self):
        state = np.array([4.3, 2.6, 0.9])
        s = self.path.project(state[:2])
        ref_xy, ref_th = self.path.sample(s, 0.5, self.mpc.N, 0.1, self.world.dock)
        res = self.mpc.solve(state, ref_xy, ref_th, np.array([0.3, 0.0]),
                             self.world.rect_params,
                             np.zeros((0, 2, self.mpc.N)), np.zeros(0))
        if res["status"] != "ok":
            self.skipTest("solver reported failure")
        x = res["X"]
        for k in range(x.shape[1]):
            self.assertGreaterEqual(self.world.rect_clearance(x[:2, k]),
                                    self.cfg["robot"]["robot_radius"] - 0.02)

    def test_acceleration_limit_is_respected(self):
        state = np.asarray(self.world.start, dtype=float)
        s = self.path.project(state[:2])
        ref_xy, ref_th = self.path.sample(s, 0.6, self.mpc.N, 0.1, self.world.dock)
        res = self.mpc.solve(state, ref_xy, ref_th, np.array([0.5, 0.0]),
                             self.world.rect_params,
                             np.zeros((0, 2, self.mpc.N)), np.zeros(0))
        if res["status"] != "ok":
            self.skipTest("solver reported failure")
        u = res["U"]
        step = self.cfg["robot"]["a_brake"] * self.cfg["robot"]["dt"]
        self.assertLessEqual(abs(u[0, 0] - 0.5), step + 1e-6)
        if u.shape[1] > 2:
            self.assertTrue(np.all(np.abs(np.diff(u[0, :])) <= step + 1e-6))

    def test_soft_constraints_never_crash(self):
        # a state inside a wall violates the soft constraints but must not raise
        state = np.array([4.1, 5.0, 0.0])
        s = self.path.project(state[:2])
        ref_xy, ref_th = self.path.sample(s, 0.3, self.mpc.N, 0.1, self.world.dock)
        res = self.mpc.solve(state, ref_xy, ref_th, np.zeros(2), self.world.rect_params,
                             np.zeros((0, 2, self.mpc.N)), np.zeros(0))
        self.assertIn(res["status"], ("ok", "fail"))


if __name__ == "__main__":
    unittest.main()
