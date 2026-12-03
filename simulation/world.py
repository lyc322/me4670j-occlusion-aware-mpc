"""Static 2D world model: rectangular walls/furniture, dock pose, ray casting.

Nothing in this module knows about the controller. It is shared by
* the simulator (ground truth, collision checks),
* the LiDAR model (ray casting),
* the grid planner (occupancy + inflation),
* the occlusion analysis (visible / occluded free space),
* the MPC (static-obstacle constraints).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangular obstacle given by its extents."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    label: str = "obstacle"

    # ---------------------------------------------------------------- geometry
    @property
    def center(self) -> np.ndarray:
        return np.array([0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax)])

    @property
    def half(self) -> np.ndarray:
        return np.array([0.5 * (self.xmax - self.xmin), 0.5 * (self.ymax - self.ymin)])

    def contains(self, point, shrink: float = 0.0) -> bool:
        x, y = float(point[0]), float(point[1])
        return (self.xmin + shrink < x < self.xmax - shrink
                and self.ymin + shrink < y < self.ymax - shrink)

    def distance(self, point) -> float:
        """Euclidean distance from ``point`` to the rectangle (0 inside)."""
        x, y = float(point[0]), float(point[1])
        dx = max(self.xmin - x, 0.0, x - self.xmax)
        dy = max(self.ymin - y, 0.0, y - self.ymax)
        return float(np.hypot(dx, dy))

    def ray_distance(self, origin, direction, max_range: float) -> float:
        """Slab-method ray/box intersection; returns ``max_range`` on a miss."""
        ox, oy = float(origin[0]), float(origin[1])
        dx, dy = float(direction[0]), float(direction[1])
        t_near, t_far = 0.0, max_range
        for o, d, lo, hi in ((ox, dx, self.xmin, self.xmax), (oy, dy, self.ymin, self.ymax)):
            if abs(d) < 1e-12:
                if o < lo or o > hi:
                    return max_range
                continue
            t1, t2 = (lo - o) / d, (hi - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)
            if t_near > t_far:
                return max_range
        return float(t_near) if t_near > 0.0 else float(t_far)

    def corners(self) -> np.ndarray:
        return np.array([[self.xmin, self.ymin], [self.xmax, self.ymin],
                         [self.xmax, self.ymax], [self.xmin, self.ymax]])


@dataclass(frozen=True)
class Circle:
    """Dynamic obstacle / target circle."""

    x: float
    y: float
    radius: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y])

    def distance(self, point) -> float:
        return float(np.hypot(float(point[0]) - self.x, float(point[1]) - self.y)) - self.radius

    def ray_distance(self, origin, direction, max_range: float) -> float:
        """Return the entry distance of the ray into this circle (``max_range`` = miss)."""
        oc = np.array([self.x - float(origin[0]), self.y - float(origin[1])])
        proj = float(oc @ direction)
        perp2 = float(oc @ oc) - proj * proj
        r2 = self.radius * self.radius
        if perp2 > r2:
            return max_range
        offset = np.sqrt(r2 - perp2)
        t0 = proj - offset
        t1 = proj + offset
        if t1 < 0.0:
            return max_range          # circle entirely behind the ray origin
        if t0 > 0.0:
            return float(t0)          # normal case: ray enters the circle
        return 0.0                    # origin is inside the circle


class World:
    """Static map + geometric queries used everywhere in the project.

    Parameters
    ----------
    cfg : dict
        The ``map`` config section (``width``, ``height``, ``walls``, ``furniture``,
        ``dock``) plus ``robot_radius`` / ``target_radius`` from the ``robot`` section.
    """

    def __init__(self, cfg: dict, robot_radius: float = 0.17, target_radius: float = 0.25):
        self.width = float(cfg["width"])
        self.height = float(cfg["height"])
        self.robot_radius = float(robot_radius)
        self.target_radius = float(target_radius)

        self.walls = [Rect(*w, label=f"wall_{i}") for i, w in enumerate(cfg.get("walls", []))]
        self.furniture = [Rect(*f, label=f"furniture_{i}")
                          for i, f in enumerate(cfg.get("furniture", []))]
        self.rects: list[Rect] = self.walls + self.furniture

        self.dock = np.array(cfg["dock"], dtype=float)
        self.start = np.array(cfg.get("start", [0.5, 0.5, 0.0]), dtype=float)

        # Pre-computable rect parameters for the MPC slots (cx, cy, hx, hy).
        self.rect_params = np.array(
            [[r.center[0], r.center[1], r.half[0], r.half[1]] for r in self.rects],
            dtype=float,
        ).reshape(-1, 4)

    # ------------------------------------------------------------ scalar queries
    def inside_bounds(self, point, clearance: float = 0.0) -> bool:
        x, y = float(point[0]), float(point[1])
        return (clearance <= x <= self.width - clearance
                and clearance <= y <= self.height - clearance)

    def rect_clearance(self, point) -> float:
        """Distance to the closest static rectangle (0 if inside one)."""
        if not self.rects:
            return np.inf
        return min(r.distance(point) for r in self.rects)

    def wall_clearance(self, point) -> float:
        """Signed clearance to the closest obstacle surface, including the boundary."""
        x, y = float(point[0]), float(point[1])
        boundary = min(x, self.width - x, y, self.height - y)
        return min(boundary, self.rect_clearance(point))

    def is_free(self, point, radius: float = 0.0) -> bool:
        """True when a disc of ``radius`` centred at ``point`` stays in free space."""
        if not self.inside_bounds(point, radius):
            return False
        return all(not r.contains(point, shrink=-radius) for r in self.rects)

    def is_static_free(self, point, tol: float = 0.0) -> bool:
        """Point (not a disc) outside every rectangle and inside the boundary."""
        if not self.inside_bounds(point, tol):
            return False
        return self.rect_clearance(point) > tol

    def segment_clear(self, start, end, clearance: float = 0.0) -> bool:
        """Straight-line clearance test used to shortcut A* paths."""
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length < 1e-9:
            return self.is_free(start, clearance)
        direction = delta / length
        steps = max(2, int(np.ceil(length / 0.02)))
        for i in range(steps + 1):
            p = start + direction * (length * i / steps)
            if not self.is_free(p, clearance):
                return False
        return True

    # -------------------------------------------------------------- ray casting
    def cast_rays(self, origin, direction, max_range: float) -> float:
        """Distance to the first static obstacle along one unit ``direction``."""
        per_ray = max_range
        for x_axis, o in ((0, float(origin[0])), (1, float(origin[1]))):
            d = float(direction[x_axis])
            if abs(d) < 1e-12:
                continue
            limit = (self.width if d > 0 else 0.0) if x_axis == 0 else \
                    (self.height if d > 0 else 0.0)
            t = (limit - o) / d
            if 0.0 < t < per_ray:
                per_ray = t
        for rect in self.rects:
            t = rect.ray_distance(origin, direction, per_ray)
            if t < per_ray:
                per_ray = t
        return per_ray

    def ray_distance(self, origin, direction, max_range: float,
                     obstacles=()) -> float:
        """Distance including dynamic circles (``obstacles`` is a list of ``Circle``)."""
        best = self.cast_rays(origin, direction, max_range)
        for circle in obstacles:
            best = min(best, circle.ray_distance(origin, direction, best))
        return best

    # ------------------------------------------------------------------ helpers
    def dock_pretarget(self, distance: float) -> np.ndarray:
        """Point ``distance`` metres in front of the dock, along -dock_heading."""
        theta = float(self.dock[2])
        return np.array([self.dock[0] - distance * np.cos(theta),
                         self.dock[1] - distance * np.sin(theta)])

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "walls": [[r.xmin, r.ymin, r.xmax, r.ymax] for r in self.walls],
            "furniture": [[r.xmin, r.ymin, r.xmax, r.ymax] for r in self.furniture],
            "dock": self.dock.tolist(),
        }
