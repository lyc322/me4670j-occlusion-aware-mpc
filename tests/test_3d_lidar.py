"""3D sensor equivalence: MuJoCo rays must reproduce the 2D ray caster.

Written as ``unittest`` cases so the repository's CI (``python -m unittest
discover -s tests``) collects them too; they are skipped when ``mujoco`` is not
installed, which keeps the CI job on ``requirements.txt`` lean.  ``pytest``
collects this file as well.
"""
from __future__ import annotations

import unittest

import numpy as np

try:                                    # optional dependency
    import mujoco  # noqa: F401
    HAS_MUJOCO = True
except Exception:                       # pragma: no cover - import guard
    HAS_MUJOCO = False

if HAS_MUJOCO:
    from experiments import scenarios
    from simulation.mujoco_lidar import MuJoCoLidar
    from simulation.mujoco_scene import MuJoCoScene
    from simulation.simulator import ClosedLoopSimulator
    from simulation.world import Circle


@unittest.skipUnless(HAS_MUJOCO, "needs mujoco (pip install -r requirements-3d.txt)")
class Test3DLidar(unittest.TestCase):
    def setUp(self):
        self.sim = ClosedLoopSimulator(scenarios.get("corner"), method="C", seed=0)
        self.lidar_3d = MuJoCoLidar(self.sim.cfg["perception"]["lidar"], self.sim.world,
                                    self.sim.cfg["robot"]["robot_radius"])

    def test_scene_builds_from_the_2d_world(self):
        scene = MuJoCoScene(self.sim.world)
        self.assertGreaterEqual(scene.model.ngeom, len(self.sim.world.rects))

    def test_3d_ranges_match_2d_without_targets(self):
        points = np.asarray(self.sim.path.points, dtype=float)
        for k in np.linspace(0, len(points) - 2, 4).astype(int):
            heading = float(np.arctan2(points[k + 1][1] - points[k][1],
                                       points[k + 1][0] - points[k][0]))
            pose = np.array([points[k][0], points[k][1], heading])
            r2 = self.sim.lidar.scan(pose)["ranges"]
            r3 = self.lidar_3d.scan(pose)["ranges"]
            with self.subTest(pose=pose):
                self.assertLess(float(np.abs(r2 - r3).max()), 1e-3)

    def test_3d_ranges_match_2d_with_a_target(self):
        pose = np.array([2.0, 1.5, 0.4])
        circle = Circle(x=3.0, y=2.0, radius=0.25)
        r2 = self.sim.lidar.scan(pose, obstacles=(circle,))["ranges"]
        r3 = self.lidar_3d.scan(pose, obstacles=(circle,))["ranges"]
        self.assertLess(float(np.abs(r2 - r3).max()), 1e-3)

    def test_mujoco_lidar_is_a_drop_in(self):
        self.sim.lidar = self.lidar_3d
        result = self.sim.run()
        self.assertIn(result["status"], {"docked", "timeout", "collision", "mpc_failure"})
        self.assertGreater(result["t_steps"], 0)


if __name__ == "__main__":                # python tests/test_3d_lidar.py
    unittest.main(verbosity=2)
