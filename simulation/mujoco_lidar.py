"""Drop-in LiDAR replacement that measures ranges in a 3D MuJoCo scene.

``MuJoCoLidar`` subclasses :class:`simulation.lidar.Lidar` and overrides only
``scan``: the noise policy, the map subtraction (``dynamic_points``), the ray
angles and the returned dictionary are the base class's.  So the closed loop can
be moved to 3D sensing with one line::

    sim = ClosedLoopSimulator(scenario, method="C", seed=0)
    sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                            sim.cfg["robot"]["robot_radius"])
    result = sim.run()

Requires ``mujoco``; see ``requirements-3d.txt``.
"""
from __future__ import annotations

import numpy as np

from simulation.lidar import Lidar
from simulation.mujoco_scene import MuJoCoScene
from simulation.raycast import ray_angles, ray_directions


class MuJoCoLidar(Lidar):
    """Same interface as ``Lidar``, but the rays are cast in the 3D scene."""

    def __init__(self, cfg: dict, world, robot_radius: float = 0.17, scene=None):
        super().__init__(cfg, world, robot_radius)
        self.scene = scene if scene is not None else MuJoCoScene(world)

    def scan(self, pose, obstacles=(), rng: np.random.Generator | None = None) -> dict:
        pose = np.asarray(pose, dtype=float)
        self.scene.set_circles(tuple(obstacles))
        dirs = ray_directions(self.n_rays, float(pose[2]))
        ranges = self.scene.ranges(pose, dirs, self.max_range)
        # the hit / no-return decision is taken before the noise, exactly as the
        # 2D model does, so a no-return ray cannot look like a floating detection
        detected = ranges < self.max_range - 1e-6
        if self.noise_std > 0.0 and rng is not None:
            ranges = ranges.copy()
            n_hits = int(detected.sum())
            if n_hits:
                ranges[detected] = (ranges[detected]
                                    + rng.normal(0.0, self.noise_std, size=n_hits))
        ranges = np.clip(ranges, 0.0, self.max_range)
        points = pose[:2] + ranges[:, None] * dirs
        return {
            "angles": ray_angles(self.n_rays, float(pose[2])),
            "ranges": ranges,
            "points": points,
            "detected": detected,
        }
