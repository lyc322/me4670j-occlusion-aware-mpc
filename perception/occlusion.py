"""Occlusion analysis on the known static map (Phase 5).

The controller knows the static map, therefore it can tell, for every free cell of a
local grid, whether the current viewpoint can see it:

* ``visible``  - free cell with an unobstructed line of sight to the robot;
* ``shadow``   - free cell that is *occluded by static geometry*; a dynamic target may
  be there without being observed (unknown != obstacle, unknown != safe);
* ``frontier`` - shadow cell that touches visible free space: the places where a hidden
  target can emerge (the "blind corner" boundary);
* ``reach_*``  - where a hidden target could have travelled to within a given time,
  assuming it moves through free space with at most ``v_hidden`` m/s.

Everything is computed analytically from the rectangles, not by rasterising LiDAR
returns, so the analysis is clean and cheap enough for a 10 Hz control loop.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


class OcclusionAnalysis:
    def __init__(self, world, occlusion_cfg: dict, robot_radius: float = 0.17,
                 target_radius: float = 0.25):
        self.world = world
        self.res = float(occlusion_cfg.get("resolution", 0.08))
        self.nx = int(np.ceil(world.width / self.res))
        self.ny = int(np.ceil(world.height / self.res))
        xs = (np.arange(self.nx) + 0.5) * self.res
        ys = (np.arange(self.ny) + 0.5) * self.res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        self.points = np.stack([gx, gy], axis=-1)          # (nx, ny, 2)
        self.flat_points = np.stack([gx.ravel(), gy.ravel()], axis=1)

        # Cells a target *centre* can occupy without touching a wall.
        clearance = np.array([world.rect_clearance(p) for p in self.flat_points])
        ins = ((self.flat_points[:, 0] > target_radius) & (self.flat_points[:, 0] < world.width - target_radius)
               & (self.flat_points[:, 1] > target_radius) & (self.flat_points[:, 1] < world.height - target_radius))
        self.free = ((clearance > target_radius) & ins).reshape(self.nx, self.ny)
        self._rects = [(r.xmin, r.ymin, r.xmax, r.ymax) for r in world.rects]

        # Cached result of the last analysis (handy for plotting).
        self.state: dict | None = None

    # -------------------------------------------------------------- visibility
    def _blocked(self, origin) -> np.ndarray:
        """True where the segment origin -> cell is intersected by a static rectangle."""
        pts = self.flat_points
        n = pts.shape[0]
        ox, oy = float(origin[0]), float(origin[1])
        blocked = np.zeros(n, dtype=bool)
        for xmin, ymin, xmax, ymax in self._rects:
            t_enter = np.zeros(n)
            t_exit = np.ones(n)
            for axis, lo, hi, o in ((0, xmin, xmax, ox), (1, ymin, ymax, oy)):
                d = pts[:, axis] - o
                parallel = np.abs(d) < 1e-12
                safe = np.where(parallel, 1.0, d)
                t1 = (lo - o) / safe
                t2 = (hi - o) / safe
                lo_t = np.minimum(t1, t2)
                hi_t = np.maximum(t1, t2)
                inside = (lo <= o <= hi)
                lo_t = np.where(parallel, -np.inf if inside else np.inf, lo_t)
                hi_t = np.where(parallel, np.inf if inside else -np.inf, hi_t)
                t_enter = np.maximum(t_enter, lo_t)
                t_exit = np.minimum(t_exit, hi_t)
            blocked |= (t_enter <= t_exit) & (t_exit > 0.0) & (t_enter < 1.0)
        return blocked

    # ------------------------------------------------------------------ analyse
    def analyse(self, pose, v_hidden: float = 0.5, horizon: float = 2.0,
                reach_steps: int = 5, dt: float = 0.1) -> dict:
        origin = np.asarray(pose, dtype=float).reshape(-1)[:2]
        free = self.free
        blocked = self._blocked(origin).reshape(self.nx, self.ny)
        visible = free & ~blocked
        shadow = free & blocked

        # Frontier: shadow cells with a visible free neighbour (4-connectivity).
        neigh = np.zeros_like(visible)
        neigh[1:, :] |= visible[:-1, :]
        neigh[:-1, :] |= visible[1:, :]
        neigh[:, 1:] |= visible[:, :-1]
        neigh[:, :-1] |= visible[:, 1:]
        frontier = shadow & neigh

        # Distance to the frontier / to shadow space, in metres.
        d_frontier = (ndimage.distance_transform_edt(~frontier) * self.res
                      if frontier.any() else np.full_like(self.points[..., 0], 1e3))
        d_shadow = (ndimage.distance_transform_edt(~shadow) * self.res
                    if shadow.any() else np.full_like(self.points[..., 0], 1e3))

        # Where a hidden target could be after k * dt seconds (free space only).
        # One BFS iteration moves the wavefront by one cell, i.e. res / v_hidden s.
        structure = np.ones((3, 3), dtype=bool)
        reach_masks, reach_times = [], []
        reach = shadow.copy()
        max_iter = int(np.ceil(v_hidden * horizon / self.res)) if v_hidden > 0 else 0
        sample_every = max(1, int(np.ceil(max(1, max_iter) / max(1, reach_steps))))
        for it in range(max_iter + 1):
            if it % sample_every == 0 or it == max_iter:
                reach_masks.append(reach.copy())
                reach_times.append(it * self.res / max(v_hidden, 1e-6))
            reach = ndimage.binary_dilation(reach, structure=structure) & free
            if not reach.any():
                break

        state = {
            "origin": origin,
            "free": free,
            "visible": visible,
            "shadow": shadow,
            "frontier": frontier,
            "d_frontier": d_frontier,
            "d_shadow": d_shadow,
            "reach_masks": reach_masks,
            "reach_times": np.asarray(reach_times),
            "resolution": self.res,
        }
        self.state = state
        return state

    # ----------------------------------------------------------------- sampling
    def sample_field(self, field: np.ndarray, points) -> np.ndarray:
        """Bilinear-ish (nearest-cell) sampling of a grid field at world points."""
        pts = np.atleast_2d(np.asarray(points, dtype=float).reshape(-1, 2))
        i = np.clip((pts[:, 0] / self.res).astype(int), 0, self.nx - 1)
        j = np.clip((pts[:, 1] / self.res).astype(int), 0, self.ny - 1)
        return field[i, j].astype(float)

    def cell_index(self, point) -> tuple[int, int]:
        i = int(np.clip(point[0] / self.res, 0, self.nx - 1))
        j = int(np.clip(point[1] / self.res, 0, self.ny - 1))
        return i, j

    # ------------------------------------------------------------- diagnostics
    def shadow_overlap(self, centre, radius: float) -> float:
        """Fraction of the disc ``(centre, radius)`` currently inside shadow space."""
        state = self.state
        if state is None:
            return 0.0
        gi = max(1, int(np.ceil(radius / self.res)))
        i0, j0 = self.cell_index(centre)
        i_lo, i_hi = max(0, i0 - gi), min(self.nx, i0 + gi + 1)
        j_lo, j_hi = max(0, j0 - gi), min(self.ny, j0 + gi + 1)
        sub = state["shadow"][i_lo:i_hi, j_lo:j_hi]
        if sub.size == 0:
            return 0.0
        pts = self.points[i_lo:i_hi, j_lo:j_hi].reshape(-1, 2)
        inside = np.linalg.norm(pts - np.asarray(centre), axis=1) <= radius
        if not inside.any():
            return 0.0
        return float(sub.reshape(-1)[inside].mean())
