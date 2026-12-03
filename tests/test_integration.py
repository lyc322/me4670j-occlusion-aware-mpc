"""Integration tests: the closed loop must dock and satisfy the Phase-1 acceptance."""
import unittest

import numpy as np

from experiments import scenarios
from simulation.simulator import ClosedLoopSimulator


class TestClosedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scenario = scenarios.get("static_map")
        cls.sim = ClosedLoopSimulator(scenario, method="A", seed=0)
        cls.result = cls.sim.run()

    def test_docking_success(self):
        self.assertTrue(self.result["success"], self.result["status"])

    def test_phase1_acceptance(self):
        check = self.sim.dock.check(
            np.array([self.result["log"][-1][k] for k in ("x", "y", "th")]),
            np.array([self.result["log"][-1]["v"], self.result["log"][-1]["w"]]),
            np.asarray(self.sim.world.dock))
        self.assertLess(check["pos_err"], 0.05)
        self.assertLess(check["head_err_deg"], 5.0)
        self.assertLess(abs(check["v"]), 0.05)
        self.assertLess(abs(check["w"]), 0.10)

    def test_no_collision_and_time_reasonable(self):
        self.assertEqual(len(self.result["collisions"]), 0)
        self.assertLess(self.result["time"], 60.0)
        self.assertGreater(self.result["path_length"], 8.0)

    def test_solver_latency(self):
        self.assertLess(self.result["solve_ms_mean"], 120.0)
        self.assertLess(self.result["solve_ms_p95"], 250.0)

    def test_log_is_consistent(self):
        log = self.result["log"]
        self.assertGreater(len(log), 20)
        xs = np.array([row["x"] for row in log])
        ys = np.array([row["y"] for row in log])
        times = [row["t"] for row in log]
        self.assertTrue(all(b > a for a, b in zip(times[:-1], times[1:])))
        self.assertGreater(xs.max() - xs.min(), 5.0)
        self.assertGreater(ys.max() - ys.min(), 3.0)


class TestMethodsDiffer(unittest.TestCase):
    def _profile(self, method):
        scenario = scenarios.get("blind_wall1")
        sim = ClosedLoopSimulator(scenario, method=method, seed=0)
        return sim.profile

    def test_profiles(self):
        self.assertFalse(self._profile("A")["use_velocity"])
        self.assertTrue(self._profile("B")["use_velocity"])
        self.assertTrue(self._profile("C")["occlusion"])
        self.assertEqual(self._profile("A")["coast_frames"], 0)

    def test_occlusion_method_runs(self):
        scenario = scenarios.get("corner")
        sim = ClosedLoopSimulator(scenario, method="C", seed=0)
        result = sim.run()
        self.assertIn(result["status"], ("docked", "timeout", "collision"))
        self.assertGreater(result["t_steps"], 5)


if __name__ == "__main__":
    unittest.main()

