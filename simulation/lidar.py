"""LiDAR model (Phase 3, guide section 04).

360 deg / 180 rays / 3 m / 0.01 m range noise. A ray only returns the *first* hit, so
anything behind a wall is invisible to the controller - which is exactly the mechanism
that makes the occlusion problem non-trivial.
"""
from __future__ import annotations

import numpy as np

from .raycast import cast_batch, ray_angles, ray_directions


class Lidar:
    def __init__(self, cfg: dict, world, robot_radius: float = 0.17):
        self.n_rays = int(cfg["n_rays"])
        self.max_range = float(cfg["max_range"])
        self.noise_std = float(cfg["noise_std"])
        self.static_filter_tol = float(cfg["static_filter_tol"])
        self.world = world
        self.robot_radius = robot_radius

    def scan(self, pose, obstacles=(), rng: np.random.Generator | None = None) -> dict:
        """Return ranges, world-frame hit points and the hit/no-return mask."""
        pose = np.asarray(pose, dtype=float)
        origin = pose[:2]
        dirs = ray_directions(self.n_rays, float(pose[2]))
        ranges = cast_batch(self.world, origin, dirs, self.max_range, obstacles)
        # The hit / no-return decision must be taken *before* the noise is added:
        # otherwise a ray that reached nothing can be pushed below max_range by the
        # noise and look like a detection floating in free space.
        detected = ranges < self.max_range - 1e-6
        if self.noise_std > 0.0 and rng is not None:
            ranges = ranges.copy()
            n_hits = int(detected.sum())
            if n_hits:
                ranges[detected] = (ranges[detected]
                                    + rng.normal(0.0, self.noise_std, size=n_hits))
        ranges = np.clip(ranges, 0.0, self.max_range)
        points = origin + ranges[:, None] * dirs
        return {
            "angles": ray_angles(self.n_rays, float(pose[2])),
            "ranges": ranges,
            "points": points,
            "detected": detected,
        }

    # --------------------------------------------------------------- filtering
    def filter_static(self, points: np.ndarray, detected: np.ndarray,
                      tol: float | None = None) -> np.ndarray:
        """Drop returns that lie on the known static map (walls / furniture).

        The map is known, so a return whose distance to the closest static surface is
        within the sensor noise band cannot be a dynamic obstacle.
        """
        tol = self.static_filter_tol if tol is None else tol
        if points.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        pts = points[detected]
        keep = np.ones(pts.shape[0], dtype=bool)
        if pts.size:
            d = np.array([self.world.wall_clearance(p) for p in pts])
            keep = d > tol
        out = np.zeros(points.shape[0], dtype=bool)
        out[np.flatnonzero(detected)] = keep
        return out

    def dynamic_points(self, scan: dict, tol: float | None = None) -> np.ndarray:
        """World-frame points believed to belong to dynamic objects (N, 2)."""
        mask = self.filter_static(scan["points"], scan["detected"], tol)
        return scan["points"][mask]

