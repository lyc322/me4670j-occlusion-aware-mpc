"""Unit tests: LiDAR model, Kalman filter, tracker and occlusion analysis."""
import unittest

import numpy as np

from configs import load_all
from perception.kalman_filter import ConstantVelocityKF
from perception.occlusion import OcclusionAnalysis
from perception.tracker import Tracker, fit_circle_center
from simulation.lidar import Lidar
from simulation.world import Circle, World


class TestLidar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(cls.cfg["map"], 0.17, 0.25)
        cls.lidar = Lidar(cls.cfg["perception"]["lidar"], cls.world, 0.17)

    def test_360_coverage(self):
        scan = self.lidar.scan((0.5, 0.5, 0.0), rng=np.random.default_rng(0))
        self.assertEqual(scan["ranges"].shape, (180,))
        self.assertGreater(int(scan["detected"].sum()), 10)
        angles = np.asarray(scan["angles"])
        self.assertLessEqual(abs(float(np.min(angles))), np.pi + 1e-6)
        self.assertAlmostEqual(float(angles[1] - angles[0]), 2.0 * np.pi / 180, places=9)

    def test_static_returns_are_filtered(self):
        # includes the four map-boundary faces: those are static too
        for pose in ((4.85, 2.6, 0.0), (9.6, 7.6, 0.0), (0.4, 0.4, 0.0)):
            scan = self.lidar.scan(pose, rng=None)
            mask = self.lidar.filter_static(scan["points"], scan["detected"])
            self.assertEqual(int(mask.sum()), 0,
                             f"static returns must not look dynamic at {pose}")

    def test_dynamic_circle_is_kept(self):
        pose = (1.6, 1.6, 0.0)
        circle = Circle(1.0, 1.0, 0.25)
        scan = self.lidar.scan(pose, obstacles=[circle], rng=None)
        dyn = self.lidar.dynamic_points(scan)
        self.assertGreater(len(dyn), 3)
        self.assertTrue(np.all(np.linalg.norm(dyn - np.array([1.0, 1.0]), axis=1) < 0.4))

    def test_occlusion_blocks_a_hidden_circle(self):
        # wall_1 spans x in [3.9, 4.3], y in [3.2, 8.0]
        pose = (2.0, 2.0, 0.6)
        hidden = Circle(4.6, 4.6, 0.25)
        scan = self.lidar.scan(pose, obstacles=[hidden], rng=None)
        dyn = self.lidar.dynamic_points(scan)
        self.assertLess(len(dyn), 4, "a target behind wall_1 must be invisible")

    def test_noise_creates_no_phantom_dynamic_points(self):
        pose = (9.6, 7.6, 0.0)
        scan = self.lidar.scan(pose, rng=np.random.default_rng(1))
        self.assertEqual(len(self.lidar.dynamic_points(scan)), 0)

    def test_no_return_rays_stay_undetected(self):
        pose = (5.0, 1.0, 0.0)
        scan = self.lidar.scan(pose, rng=np.random.default_rng(2))
        self.assertTrue(np.all(scan["ranges"][~scan["detected"]]
                               >= self.lidar.max_range - 1e-9))


class TestKalman(unittest.TestCase):
    def test_constant_velocity_converges(self):
        kf = ConstantVelocityKF(dt=0.1, q_pos=0.02, q_vel=0.5, r_meas=0.04)
        pos = np.array([0.0, 0.0])
        vel = np.array([0.5, -0.2])
        rng = np.random.default_rng(7)
        kf.init_state(pos)
        for _ in range(80):
            pos = pos + vel * 0.1
            kf.predict()
            kf.update(pos + rng.normal(0.0, 0.01, size=2))
        self.assertLess(np.linalg.norm(kf.position - pos), 0.05)
        self.assertLess(np.linalg.norm(kf.velocity - vel), 0.08)

    def test_predict_ahead(self):
        kf = ConstantVelocityKF(dt=0.1)
        kf.init_state(np.array([1.0, 2.0]), np.array([0.4, 0.0]))
        ahead = np.asarray(kf.predict_ahead(5)[0]).ravel()
        self.assertAlmostEqual(float(ahead[0]), 1.2, places=6)
        self.assertAlmostEqual(float(ahead[1]), 2.0, places=6)


class TestTracker(unittest.TestCase):
    def test_circle_fit_recovers_centre(self):
        theta = np.linspace(-0.6, 0.6, 24)
        centre = np.array([3.0, 4.0])
        pts = centre + 0.25 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
        fitted, ok = fit_circle_center(pts, 0.25)
        self.assertTrue(ok)
        self.assertLess(np.linalg.norm(fitted - centre), 0.02)

    def test_track_is_confirmed_and_followed(self):
        cfg = load_all()
        world = World(cfg["map"], 0.17, 0.25)
        tracker = Tracker(cfg["perception"]["tracker"], world, 0.25, 0.1)
        centre = np.array([2.0, 2.0])
        theta = np.linspace(0, 2 * np.pi, 40)
        tracks = []
        for _ in range(10):
            centre = centre + np.array([0.05, 0.0])
            pts = centre + 0.25 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
            tracks = tracker.update(pts, coast_frames=6)
        self.assertGreaterEqual(len(tracks), 1)
        self.assertLess(np.linalg.norm(tracks[0].pos - centre), 0.15)

    def test_track_is_dropped_after_coasting(self):
        cfg = load_all()
        world = World(cfg["map"], 0.17, 0.25)
        tracker = Tracker(cfg["perception"]["tracker"], world, 0.25, 0.1)
        centre = np.array([2.0, 2.0])
        theta = np.linspace(0, 2 * np.pi, 40)
        for _ in range(5):
            pts = centre + 0.25 * np.stack([np.cos(theta), np.sin(theta)], axis=1)
            tracker.update(pts, coast_frames=3)
        for _ in range(6):
            tracks = tracker.update(np.zeros((0, 2)), coast_frames=3)
        self.assertEqual(len(tracks), 0)


class TestOcclusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(cls.cfg["map"], 0.17, 0.25)
        cls.analysis = OcclusionAnalysis(cls.world, cls.cfg["perception"]["occlusion"])

    def test_visible_and_shadow_partition_free_space(self):
        state = self.analysis.analyse((1.0, 1.0), 0.5, 2.0, 5)
        free = state["free"]
        self.assertFalse(np.any(state["visible"] & state["shadow"]))
        self.assertFalse(np.any((state["visible"] | state["shadow"]) & ~free))
        self.assertGreater(int(state["shadow"].sum()), 0)

    def test_wall_blocks_line_of_sight(self):
        state = self.analysis.analyse((4.6, 2.4), 0.5, 2.0, 5)
        pts = self.analysis.points
        hidden = state["shadow"] & (pts[..., 0] < 3.9) & (pts[..., 1] > 3.6)
        self.assertTrue(hidden.any(), "the room behind wall_1 must be occluded")
        visible = state["visible"] & (pts[..., 0] < 4.0) & (pts[..., 1] < 2.0)
        self.assertTrue(visible.any(), "the corridor in front must be visible")

    def test_reachable_set_grows(self):
        state = self.analysis.analyse((1.0, 1.0), 0.5, 2.0, 5)
        masks = state["reach_masks"]
        self.assertGreaterEqual(len(masks), 2)
        for first, second in zip(masks[:-1], masks[1:]):
            self.assertLessEqual(int(first.sum()), int(second.sum()) + 1)

    def test_reachable_set_stays_in_free_space(self):
        state = self.analysis.analyse((1.0, 1.0), 0.5, 2.0, 5)
        free = state["free"]
        for mask in state["reach_masks"]:
            self.assertFalse(np.any(mask & ~free))

    def test_frontier_only_next_to_visible(self):
        state = self.analysis.analyse((4.6, 2.4), 0.5, 2.0, 5)
        frontier = state["frontier"]
        self.assertTrue(frontier.any())
        self.assertTrue(np.all(frontier <= state["shadow"]))


if __name__ == "__main__":
    unittest.main()

