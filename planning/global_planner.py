"""Global path planning on the known static map (Phase 2).

An inflated occupancy grid plus 8-connected A* gives the global reference that the
finite-horizon MPC tracks. The inflation is deliberately larger than the robot radius:
A* only has to produce a *homotopically sensible* route, while the MPC still enforces
the actual collision constraints (the guide warns not to trust the A* path alone).
"""
from __future__ import annotations

import heapq

import numpy as np


def octile(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return (dx + dy) + (np.sqrt(2.0) - 2.0) * min(dx, dy)


class GridMap:
    """Boolean occupancy grid with a fixed inflation radius."""

    def __init__(self, world, resolution: float = 0.05,
                 inflation: float | None = None, margin: float = 0.06):
        self.world = world
        self.res = float(resolution)
        self.inflation = float(world.robot_radius + margin if inflation is None else inflation)
        self.nx = int(np.ceil(world.width / self.res))
        self.ny = int(np.ceil(world.height / self.res))
        xs = (np.arange(self.nx) + 0.5) * self.res
        ys = (np.arange(self.ny) + 0.5) * self.res
        self.free = np.zeros((self.nx, self.ny), dtype=bool)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                self.free[i, j] = world.is_free((x, y), self.inflation)

    # ---------------------------------------------------------- conversions
    def to_index(self, point) -> tuple[int, int]:
        return (int(np.clip(point[0] / self.res, 0, self.nx - 1)),
                int(np.clip(point[1] / self.res, 0, self.ny - 1)))

    def to_world(self, index) -> np.ndarray:
        return np.array([(index[0] + 0.5) * self.res, (index[1] + 0.5) * self.res])

    def is_free(self, index) -> bool:
        i, j = index
        return 0 <= i < self.nx and 0 <= j < self.ny and bool(self.free[i, j])

    def nearest_free(self, index, radius_cells: int = 40) -> tuple[int, int] | None:
        """Breadth-first search for the closest free cell (used for start/goal snapping)."""
        if self.is_free(index):
            return index
        best, best_d = None, np.inf
        for di in range(-radius_cells, radius_cells + 1):
            for dj in range(-radius_cells, radius_cells + 1):
                cand = (index[0] + di, index[1] + dj)
                if self.is_free(cand):
                    d = di * di + dj * dj
                    if d < best_d:
                        best, best_d = cand, d
        return best


_NEIGHBOURS = [(1, 0), (-1, 0), (0, 1), (0, -1),
               (1, 1), (1, -1), (-1, 1), (-1, -1)]


def astar(grid: GridMap, start_idx, goal_idx) -> list[tuple[int, int]] | None:
    """A* over the inflated grid; returns the cell path or ``None``."""
    start_idx = tuple(int(v) for v in start_idx)
    goal_idx = tuple(int(v) for v in goal_idx)
    if not grid.is_free(start_idx) or not grid.is_free(goal_idx):
        return None
    open_heap = [(octile(start_idx, goal_idx), 0.0, start_idx)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g_cost = {start_idx: 0.0}
    closed = set()
    while open_heap:
        _, g, node = heapq.heappop(open_heap)
        if node in closed:
            continue
        closed.add(node)
        if node == goal_idx:
            path = [node]
            while path[-1] in came:
                path.append(came[path[-1]])
            return path[::-1]
        for di, dj in _NEIGHBOURS:
            nxt = (node[0] + di, node[1] + dj)
            if not grid.is_free(nxt) or nxt in closed:
                continue
            step = np.sqrt(2.0) if di and dj else 1.0
            tentative = g + step
            if tentative < g_cost.get(nxt, np.inf):
                g_cost[nxt] = tentative
                came[nxt] = node
                heapq.heappush(open_heap, (tentative + octile(nxt, goal_idx), tentative, nxt))
    return None


def shortcut(path: np.ndarray, world, clearance: float, max_iter: int = 200) -> np.ndarray:
    """Line-of-sight shortcutting so the reference does not zig-zag along grid cells."""
    if len(path) < 3:
        return path
    pts = list(path)
    out = [pts[0]]
    i = 0
    while i < len(pts) - 1 and max_iter > 0:
        j = len(pts) - 1
        while j > i + 1:
            if world.segment_clear(pts[i], pts[j], clearance):
                break
            j -= 1
        out.append(pts[j])
        i = j
        max_iter -= 1
    return np.asarray(out, dtype=float)


def resample(path: np.ndarray, spacing: float = 0.05) -> np.ndarray:
    """Resample a polyline at (approximately) constant arc-length spacing."""
    path = np.asarray(path, dtype=float)
    if len(path) < 2:
        return path
    seg = np.diff(path, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = arc[-1]
    if total < 1e-9:
        return path[[0]]
    s = np.arange(0.0, total, spacing)
    s = np.append(s, total)
    x = np.interp(s, arc, path[:, 0])
    y = np.interp(s, arc, path[:, 1])
    return np.stack([x, y], axis=1)


class PathReference:
    """Arc-length parameterised reference: ``state_at(s) -> (xy, heading)``."""

    def __init__(self, points: np.ndarray, dock=None, dock_blend: float = 0.45):
        self.points = np.asarray(points, dtype=float)
        seg = np.diff(self.points, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        self.arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.length = float(self.arc[-1])
        self.dock = None if dock is None else np.asarray(dock, dtype=float)
        self.dock_blend = float(dock_blend)
        tangents = seg / np.maximum(seg_len[:, None], 1e-9)
        self.tangent = tangents

        # Heading along the path. The final approach is blended into the dock heading so
        # the terminal cost already asks for the correct docking orientation.
        headings = np.arctan2(tangents[:, 1], tangents[:, 0])
        headings = np.concatenate([headings, headings[-1:]])
        if self.dock is not None:
            remain = self.length - self.arc
            alpha = np.clip(1.0 - remain / max(self.dock_blend, 1e-6), 0.0, 1.0)
            alpha = alpha * alpha * (3 - 2 * alpha)   # smoothstep
            headings = _blend_angle(headings, self.dock[2], alpha)
        self.headings = headings

    def project(self, point) -> float:
        """Arc length of the closest point of the reference to ``point``."""
        p = np.asarray(point, dtype=float).reshape(-1)[:2]
        a = self.points[:-1]
        b = self.points[1:]
        ab = b - a
        denom = np.maximum((ab * ab).sum(axis=1), 1e-12)
        t = np.clip(((p - a) * ab).sum(axis=1) / denom, 0.0, 1.0)
        proj = a + ab * t[:, None]
        d2 = ((proj - p) ** 2).sum(axis=1)
        k = int(np.argmin(d2))
        return float(self.arc[k] + t[k] * np.linalg.norm(ab[k]))

    def state_at(self, s: float):
        s = float(np.clip(s, 0.0, self.length))
        k = int(np.searchsorted(self.arc, s, side="right") - 1)
        k = int(np.clip(k, 0, len(self.points) - 2))
        seg_len = max(self.arc[k + 1] - self.arc[k], 1e-9)
        u = (s - self.arc[k]) / seg_len
        xy = self.points[k] + u * (self.points[k + 1] - self.points[k])
        heading = float(self.headings[k] + u * (self.headings[k + 1] - self.headings[k]))
        return xy, heading

    def sample(self, s0: float, v_ref: float, horizon: int, dt: float,
               goal=None) -> tuple[np.ndarray, np.ndarray]:
        """Reference positions/headings for the MPC horizon starting at arc ``s0``.

        Beyond the end of the path the reference saturates at the goal pose so the
        terminal cost keeps asking for the docking pose instead of running away.
        """
        ref_xy = np.zeros((2, horizon + 1))
        ref_th = np.zeros(horizon + 1)
        goal = self.dock if goal is None else np.asarray(goal, dtype=float)
        for k in range(horizon + 1):
            s = s0 + v_ref * dt * k
            if s >= self.length and goal is not None:
                xy = np.asarray(goal[:2], dtype=float)
                th = float(goal[2])
            else:
                xy, th = self.state_at(s)
            ref_xy[:, k] = xy
            ref_th[k] = th
        return ref_xy, ref_th


def _blend_angle(a: np.ndarray, b: float, alpha: np.ndarray) -> np.ndarray:
    """Blend angles ``a`` (array) towards ``b`` with per-sample weight ``alpha``."""
    diff = np.arctan2(np.sin(b - a), np.cos(b - a))
    return a + alpha * diff


class GlobalPlanner:
    """A* from the current pose to the pre-dock point, then to the dock pose."""

    def __init__(self, world, robot_radius: float = 0.17, resolution: float = 0.05,
                 margin: float = 0.06, shortcut_clearance: float | None = None):
        self.world = world
        self.robot_radius = float(robot_radius)
        self.resolution = float(resolution)
        self.margin = float(margin)
        self.clearance = (self.robot_radius + 0.03 if shortcut_clearance is None
                          else float(shortcut_clearance))
        self.grid = GridMap(world, self.resolution,
                            inflation=self.robot_radius + self.margin)
        self._cache: dict[tuple, PathReference] = {}

    def plan(self, start, dock=None, pre_dock_distance: float = 0.55) -> PathReference | None:
        dock = self.world.dock if dock is None else np.asarray(dock, dtype=float)
        pre = np.array([dock[0] - pre_dock_distance * np.cos(dock[2]),
                        dock[1] - pre_dock_distance * np.sin(dock[2])])
        if not self.world.is_free(pre, self.robot_radius + 0.02):
            pre = dock[:2].copy()

        start_idx = self.grid.nearest_free(self.grid.to_index(start))
        goal_idx = self.grid.nearest_free(self.grid.to_index(pre))
        if start_idx is None or goal_idx is None:
            return None
        cells = astar(self.grid, start_idx, goal_idx)
        if cells is None:
            return None
        pts = np.array([self.grid.to_world(c) for c in cells], dtype=float)
        pts[0] = np.asarray(start[:2], dtype=float)
        pts = np.vstack([pts, pre[None, :], dock[None, :2]])
        pts = shortcut(pts, self.world, self.clearance)
        pts = resample(pts, spacing=self.resolution)
        return PathReference(pts, dock=dock)


def planning_clearance_report(world, path: PathReference, robot_radius: float) -> dict:
    """Diagnostics used by the acceptance tests (Phase 2)."""
    pts = path.points
    clear = np.array([world.wall_clearance(p) for p in pts])
    return {
        "min_clearance": float(clear.min()),
        "start_clear": float(clear[0]),
        "end_clear": float(clear[-1]),
        "n_points": int(len(pts)),
        "length": float(path.length),
        "collision_free": bool(clear.min() >= robot_radius - 1e-6),
    }
