"""Unit tests: geometry, ray casting and the world model."""
import unittest

import numpy as np

from configs import load_all
from simulation.raycast import cast_batch, ray_directions
from simulation.world import Circle, Rect, World


class TestWorld(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(cls.cfg["map"], 0.17, 0.25)

    def test_rect_distance_inside_outside(self):
        r = Rect(1.0, 1.0, 2.0, 2.0)
        self.assertEqual(r.distance((1.5, 1.5)), 0.0)
        self.assertAlmostEqual(r.distance((0.0, 1.5)), 1.0)
        self.assertAlmostEqual(r.distance((1.5, 0.0)), 1.0)
        self.assertAlmostEqual(r.distance((3.0, 3.0)), np.sqrt(2.0))

    def test_ray_distance_analytic(self):
        r = Rect(1.0, -1.0, 2.0, 1.0)
        # straight along +x from the origin must hit the near face at x = 1
        self.assertAlmostEqual(r.ray_distance((0.0, 0.0), (1.0, 0.0), 10.0), 1.0)
        # a ray that misses the box returns max_range
        self.assertAlmostEqual(r.ray_distance((0.0, 5.0), (1.0, 0.0), 10.0), 10.0)

    def test_circle_ray(self):
        c = Circle(2.0, 0.0, 0.5)
        self.assertAlmostEqual(c.ray_distance((0.0, 0.0), (1.0, 0.0), 10.0), 1.5, places=6)
        self.assertAlmostEqual(c.ray_distance((0.0, 0.0), (0.0, 1.0), 10.0), 10.0)

    def test_static_and_free(self):
        self.assertTrue(self.world.is_static_free(self.world.start[:2], 0.17))
        self.assertFalse(self.world.is_static_free((4.1, 5.0), 0.17))   # inside wall_1
        self.assertFalse(self.world.is_static_free((-1.0, 0.5), 0.17))  # outside the map

    def test_dock_pretarget(self):
        target = self.world.dock_pretarget(0.55)
        self.assertAlmostEqual(np.linalg.norm(np.asarray(target)[:2]
                                              - np.asarray(self.world.dock)[:2]), 0.55,
                               places=6)

    def test_batch_matches_scalar(self):
        rng = np.random.default_rng(3)
        origin = np.array([1.0, 1.0])
        dirs = ray_directions(64, 0.4)
        batch = cast_batch(self.world, origin, dirs, 3.0)
        for d, dist in zip(dirs, batch):
            scalar = self.world.cast_rays(origin, d, 3.0)
            self.assertAlmostEqual(float(dist), float(scalar), places=9)

    def test_rect_params_shape(self):
        params = self.world.rect_params
        self.assertEqual(params.shape[1], 4)
        self.assertEqual(params.shape[0], len(self.world.walls) + len(self.world.furniture))


if __name__ == "__main__":
    unittest.main()
