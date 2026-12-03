"""Tests for the dynamic target motion model (piecewise speeds, accel, pause, jitter)."""
import unittest

import numpy as np

from simulation.dynamic_obstacle import DynamicTarget, TargetSet


def _off_polyline(point, waypoints):
    best = 1e9
    pts = np.asarray(waypoints, dtype=float)
    for a, b in zip(pts[:-1], pts[1:]):
        seg = b - a
        length = float(np.linalg.norm(seg))
        u = seg / max(length, 1e-9)
        proj = float(np.clip(np.dot(np.asarray(point) - a, u), 0.0, length))
        best = min(best, float(np.linalg.norm(np.asarray(point) - (a + proj * u))))
    return best


class TestDynamicTarget(unittest.TestCase):
    def setUp(self):
        self.waypoints = [[1.0, 1.0], [3.0, 1.0], [3.0, 3.0]]

    def test_default_is_constant_speed_pingpong(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.5, delay=0.0)
        # 4 m out, 4 m back at 0.5 m/s -> 16 s period
        self.assertAlmostEqual(target._period, 16.0, delta=0.2)
        a = target.state_at(0.0)
        b = target.state_at(1.0)
        self.assertAlmostEqual(b["arc"] - a["arc"], 0.5, delta=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(b["vel"])), 0.5, delta=1e-6)

    def test_per_segment_speeds_are_respected(self):
        # 2 m at 0.3 m/s then 2 m at 0.8 m/s
        target = DynamicTarget(0.25, self.waypoints, speeds=[0.3, 0.8], delay=0.0)
        self.assertAlmostEqual(target.state_at(3.0)["speed"], 0.3, delta=1e-6)
        self.assertAlmostEqual(target.state_at(8.0)["speed"], 0.8, delta=1e-6)

    def test_acceleration_limits_the_speed_ramp(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.6, accel=0.2, delay=0.0)
        # one 5 ms step at 0.2 m/s^2 can add at most 1 mm/s
        v0 = target._at(0.05)[1]
        v1 = target._at(0.055)[1]
        self.assertLessEqual(abs(v1 - v0), 0.2 * 0.005 + 1e-6)
        self.assertGreater(target._at(6.0)[1], 0.55)   # it does reach cruise

    def test_pause_stops_at_every_waypoint(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.5, accel=1.0, pause=0.5,
                              delay=0.0)
        # the target must be at rest for ~0.5 s at the corner (2 m -> 4 s at 0.5 m/s)
        speeds = [target._at(t)[1] for t in np.arange(3.0, 6.0, 0.01)]
        self.assertLess(min(speeds), 0.02)
        stopped = sum(1 for s in speeds if s < 0.02)
        self.assertGreater(stopped * 0.01, 0.3)

    def test_position_is_continuous_through_corners(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.6, accel=1.0, pause=0.0,
                              jitter=0.04, delay=0.0)
        dt = 0.01
        ts = np.arange(0.0, target._period - dt, dt)
        pos = np.array([target.state_at(t)["pos"] for t in ts])
        steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        self.assertLess(float(steps.max()), 0.03)   # no teleport at the corners

    def test_jitter_keeps_the_path_near_the_polyline(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.5, jitter=0.05, delay=0.0)
        offsets = np.array([_off_polyline(target.state_at(t)["pos"], self.waypoints)
                            for t in np.arange(0.0, 8.0, 0.05)])
        self.assertLessEqual(float(offsets.max()), 0.06 + 1e-9)
        self.assertGreater(float(offsets.max()), 0.01)

    def test_delay_holds_the_target_off_stage(self):
        target = DynamicTarget(0.25, self.waypoints, speed=0.5, delay=3.0)
        self.assertFalse(target.state_at(2.9)["active"])
        self.assertIsNone(target.circle_at(2.9))
        self.assertTrue(target.state_at(3.1)["active"])

    def test_validation_style_walk_is_inside_the_map(self):
        target = DynamicTarget(0.25, self.waypoints, speeds=[0.4, 0.6], accel=0.8,
                              pause=0.3, jitter=0.03)
        pos = np.array([target.state_at(t)["pos"]
                        for t in np.arange(0.0, target._period, 0.02)])
        self.assertTrue(np.all(pos > 0.0))
        self.assertTrue(np.all(pos[:, 0] < 10.0))
        self.assertTrue(np.all(pos[:, 1] < 8.0))

    def test_target_set_helpers(self):
        set_ = TargetSet.from_specs(
            [{"waypoints": self.waypoints, "speed": 0.5, "name": "a", "delay": 0.0},
             {"waypoints": [[5.0, 5.0], [6.0, 5.0], [7.0, 5.0]], "speeds": [0.2, 0.4],
              "accel": 0.5, "pause": 0.2, "jitter": 0.02, "name": "b"}], 0.25)
        self.assertEqual(len(set_), 2)
        self.assertEqual(len(set_.circles(1.0)), 2)
        self.assertEqual([s["name"] for s in set_.truth(1.0)], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
