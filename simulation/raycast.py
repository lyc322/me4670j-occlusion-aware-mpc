"""Vectorised ray casting helpers used by the LiDAR model and the occlusion sweep.

The scalar method on :class:`~simulation.world.Rect` is correct but too slow when it
is called 180 times per scan and 600 times per episode, so the same slab/quadratic
intersections are batched here with NumPy.

Note that this module deliberately mirrors the two kinds of geometry queries that the
project needs:

* ``cast_batch``       -> interactive ray casting (what the LiDAR can see);
* ``visible_points``   -> which cells of a grid are inside the line of sight.
"""
from __future__ import annotations

import numpy as np


def _slab_hits(origin: np.ndarray, dirs: np.ndarray, lo: float, hi: float,
               axis: int, max_range: float):
    """Slab intersection for one axis. Returns (t_enter, t_exit, miss)."""
    o = float(origin[axis])
    d = dirs[:, axis]
    parallel = np.abs(d) < 1e-12
    safe = np.where(parallel, 1.0, d)
    t1 = (lo - o) / safe
    t2 = (hi - o) / safe
    t_enter = np.minimum(t1, t2)
    t_exit = np.maximum(t1, t2)
    inside = (o >= lo) and (o <= hi)
    if inside:
        t_enter = np.where(parallel, -np.inf, t_enter)
        t_exit = np.where(parallel, np.inf, t_exit)
    else:
        t_enter = np.where(parallel, np.inf, t_enter)
        t_exit = np.where(parallel, -np.inf, t_exit)
    return t_enter, t_exit


def cast_batch(world, origin, dirs: np.ndarray, max_range: float, obstacles=()) -> np.ndarray:
    """Distances to the first obstacle along each row of unit ``dirs`` (n, 2)."""
    dirs = np.atleast_2d(np.asarray(dirs, dtype=float))
    n = dirs.shape[0]
    origin = np.asarray(origin, dtype=float)
    best = np.full(n, float(max_range))

    # Outer boundary walls (the robot stays inside the 10 m x 8 m room).
    for axis, (lo_b, hi_b) in enumerate(((0.0, world.width), (0.0, world.height))):
        d = dirs[:, axis]
        o = float(origin[axis])
        parallel = np.abs(d) < 1e-12
        safe = np.where(parallel, 1.0, d)
        t_hi = (hi_b - o) / safe
        t_lo = (lo_b - o) / safe
        # NOTE: the parallel mask must be applied *after* the sign test, otherwise a ray
        # with d = +1e-16 (numerically parallel) picks up t_hi computed with safe = 1.0
        # and reports a phantom hit at the wall offset.
        t = np.where(parallel, np.inf, np.where(d > 0, t_hi, t_lo))
        t = np.where(t > 1e-9, t, np.inf)
        best = np.minimum(best, t)

    for rect in world.rects:
        te0, tx0 = _slab_hits(origin, dirs, rect.xmin, rect.xmax, 0, max_range)
        te1, tx1 = _slab_hits(origin, dirs, rect.ymin, rect.ymax, 1, max_range)
        t_enter = np.maximum(te0, te1)
        t_exit = np.minimum(tx0, tx1)
        hit = (t_enter <= t_exit) & (t_exit > 0.0)
        t = np.where(t_enter > 0.0, t_enter, 0.0)
        best = np.where(hit, np.minimum(best, t), best)

    for circle in obstacles:
        oc = np.stack([circle.x - origin[0], circle.y - origin[1]])
        proj = dirs @ oc
        perp2 = float(oc @ oc) - proj * proj
        r2 = circle.radius * circle.radius
        disc = r2 - perp2
        valid = disc >= 0.0
        offset = np.sqrt(np.where(valid, disc, 0.0))
        t0 = proj - offset
        t1 = proj + offset
        t = np.where(t0 > 1e-9, t0, np.where(t1 > 0.0, 0.0, np.inf))
        best = np.where(valid, np.minimum(best, t), best)

    return np.clip(best, 0.0, max_range)


def ray_directions(n_rays: int, heading: float, offset: float = 0.0) -> np.ndarray:
    """Unit direction vectors for ``n_rays`` evenly spaced around ``heading``."""
    angles = heading + offset + np.arange(n_rays) * (2.0 * np.pi / n_rays)
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


def ray_angles(n_rays: int, heading: float, offset: float = 0.0) -> np.ndarray:
    return heading + offset + np.arange(n_rays) * (2.0 * np.pi / n_rays)
