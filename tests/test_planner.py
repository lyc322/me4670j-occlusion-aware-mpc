"""Unit tests: global planning (A*, shortcut, arc-length reference)."""
import unittest

import numpy as np

from configs import load_all
from planning.global_planner import GlobalPlanner, GridMap, PathReference
from simulation.world import World


class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_all()
        cls.world = World(cls.cfg["map"], 0.17, 0.25)
        cls.planner = GlobalPlanner(cls.world, 0.17, resolution=0.05, margin=0.06)
        cls.path = cls.planner.plan(cls.world.start, cls.world.dock, 0.55)

    def test_path_reaches_dock_area(self):
        end = self.path.points[-1]
        self.assertLess(np.linalg.norm(np.asarray(end) - np.asarray(self.world.dock)[:2]),
                        0.6)
        self.assertAlmostEqual(float(self.path.length),
                               float(np.sum(np.linalg.norm(np.diff(self.path.points,
                                                                  axis=0), axis=1))),
                               places=6)

    def test_path_is_collision_free(self):
        for point in self.path.points:
            self.assertTrue(self.world.is_free(point, 0.17 - 1e-6),
                            f"path point {point} collides")

    def test_shortcut_does_not_lengthen(self):
        from planning.global_planner import astar, resample
        grid = GridMap(self.world, 0.05, margin=0.06)
        nodes = astar(grid, grid.to_index(self.world.start),
                      grid.to_index(self.world.dock))
        self.assertIsNotNone(nodes)
        raw = resample(np.array([grid.to_world(n) for n in nodes]), 0.05)
        raw_length = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=1)))
        self.assertLessEqual(self.path.length, raw_length + 1e-6)

    def test_reference_sampling(self):
        s = self.path.project(self.world.start[:2])
        xy, th = self.path.sample(s, 0.6, 20, 0.1, self.world.dock)
        self.assertEqual(xy.shape, (2, 21))
        self.assertEqual(th.shape, (21,))
        # the first reference point is essentially the robot itself
        self.assertLess(np.linalg.norm(xy[:, 0] - self.world.start[:2]), 0.2)
        # a reference beyond the path end saturates at the dock pose
        xy_end, _ = self.path.sample(self.path.length, 0.6, 20, 0.1, self.world.dock)
        self.assertLess(np.linalg.norm(xy_end[:, -1] - np.asarray(self.world.dock)[:2]),
                        0.05)

    def test_project_is_nearest(self):
        point = self.path.points[len(self.path.points) // 2]
        s = self.path.project(point)
        xy, _ = self.path.state_at(s)
        self.assertLess(np.linalg.norm(np.asarray(xy) - point), 0.08)


if __name__ == "__main__":
    unittest.main()

