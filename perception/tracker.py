"""LiDAR -> tracked dynamic obstacles (Phase 3 + Phase 4).

Pipeline (guide section 04):
    range data -> world coordinates -> static-map filter -> DBSCAN clustering ->
    fixed-radius circle fit -> nearest-neighbour association -> Kalman filter

The controller never sees ground truth: it only receives the track list produced here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

from .kalman_filter import ConstantVelocityKF


@dataclass
class Track:
    """One confirmed dynamic obstacle as seen by the controller."""

    id: int
    pos: np.ndarray
    vel: np.ndarray
    radius: float
    hits: int = 0
    misses: int = 0
    sigma: float = 0.0
    n_points: int = 0
    fitted: bool = False

    def to_dict(self) -> dict:
        return {"id": self.id, "pos": self.pos.tolist(), "vel": self.vel.tolist(),
                "radius": self.radius, "hits": self.hits, "misses": self.misses,
                "sigma": self.sigma, "n_points": self.n_points}


def fit_circle_center(points: np.ndarray, radius: float) -> tuple[np.ndarray, bool]:
    """Least-squares centre of a circle of *known* radius through ``points``.

    Only part of the target surface is visible, so the cluster centroid is biased
    towards the robot. A fixed-radius circle fit removes most of that bias; if the
    algebraic solution is not credible (very short arc) the centroid is returned.
    """
    pts = np.asarray(points, dtype=float)
    centroid = pts.mean(axis=0)
    if len(pts) < 4:
        return centroid, False
    A = np.column_stack([2.0 * pts, -np.ones(len(pts))])
    b = (pts ** 2).sum(axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    centre = sol[:2]
    if not np.all(np.isfinite(centre)):
        return centroid, False
    if np.linalg.norm(centre - centroid) > 2.5 * radius:
        return centroid, False
    # Gauss-Newton refinement of  sum((||p - c|| - r)^2)
    for _ in range(6):
        delta = pts - centre
        dist = np.linalg.norm(delta, axis=1) + 1e-9
        residual = dist - radius
        J = -delta / dist[:, None]
        try:
            step, *_ = np.linalg.lstsq(J, -residual, rcond=None)
        except np.linalg.LinAlgError:
            break
        centre = centre + step
        if np.linalg.norm(step) < 1e-6:
            break
    arc_rms = float(np.sqrt(np.mean((np.linalg.norm(pts - centre, axis=1) - radius) ** 2)))
    if arc_rms > 0.35 * radius or np.linalg.norm(centre - centroid) > 2.5 * radius:
        return centroid, False
    return centre, True


class _TrackState:
    __slots__ = ("kf", "hits", "misses", "id", "n_points", "fitted", "last_pos")

    def __init__(self, track_id: int, position, dt: float, cfg: dict):
        self.id = track_id
        self.kf = ConstantVelocityKF(dt=dt, q_pos=cfg["q_pos"], q_vel=cfg["q_vel"],
                                     r_meas=cfg["r_meas"])
        self.kf.init_state(position)
        self.hits = 1
        self.misses = 0
        self.n_points = 0
        self.fitted = False
        self.last_pos = np.asarray(position, dtype=float).copy()


class Tracker:
    """Multi-target tracker with configurable memory (methods A/B/C)."""

    def __init__(self, cfg: dict, world, target_radius: float, dt: float = 0.1,
                 max_tracks: int = 8):
        self.cfg = cfg
        self.world = world
        self.radius = float(target_radius)
        self.dt = float(dt)
        self.max_tracks = int(max_tracks)
        self.clusterer = DBSCAN(eps=float(cfg["cluster_eps"]),
                                min_samples=int(cfg["cluster_min_points"]))
        self.gate = float(cfg["gate"])
        self.confirm_hits = int(cfg["confirm_hits"])
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1
        self.last_detections: list[dict] = []

    # ------------------------------------------------------------------ utils
    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self.last_detections = []

    def cluster(self, points: np.ndarray) -> list[np.ndarray]:
        """DBSCAN clusters of the (already static-filtered) dynamic points."""
        if points is None or len(points) == 0:
            return []
        pts = np.asarray(points, dtype=float)
        if len(pts) < int(self.cfg["cluster_min_points"]):
            return []
        labels = self.clusterer.fit_predict(pts)
        out = []
        for label in sorted(set(labels)):
            if label < 0:
                continue
            cluster = pts[labels == label]
            if len(cluster) >= int(self.cfg["cluster_min_points"]):
                out.append(cluster)
        return out

    # --------------------------------------------------------------- main step
    def update(self, points: np.ndarray, coast_frames: int = 6) -> list[Track]:
        clusters = self.cluster(points)
        measurements, extras = [], []
        for cluster in clusters:
            centre, fitted = fit_circle_center(cluster, self.radius)
            measurements.append(centre)
            extras.append({"n_points": int(len(cluster)), "fitted": bool(fitted)})
        self.last_detections = [
            {"centre": m.tolist(), "cluster_size": e["n_points"], "fitted": e["fitted"],
             "centroid": c.mean(axis=0).tolist()}
            for m, e, c in zip(measurements, extras, clusters)
        ]

        # ---- predict
        for state in self._tracks.values():
            state.kf.predict()

        # ---- associate (Hungarian on the gated distance matrix)
        ids = list(self._tracks)
        assigned_tracks, assigned_meas = set(), set()
        if ids and measurements:
            cost = np.full((len(ids), len(measurements)), 1e6)
            for i, tid in enumerate(ids):
                pred = self._tracks[tid].kf.position
                for j, meas in enumerate(measurements):
                    dist = float(np.linalg.norm(pred - meas))
                    if dist <= self.gate:
                        cost[i, j] = dist
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if cost[i, j] < 1e6:
                    assigned_tracks.add(ids[i])
                    assigned_meas.add(j)
                    self._tracks[ids[i]].kf.update(measurements[j])
                    state = self._tracks[ids[i]]
                    state.hits += 1
                    state.misses = 0
                    state.n_points = extras[j]["n_points"]
                    state.fitted = extras[j]["fitted"]
                    state.last_pos = self._tracks[ids[i]].kf.position

        rejected = []
        for i, tid in enumerate(ids):
            if tid in assigned_tracks:
                continue
            state = self._tracks[tid]
            state.misses += 1
            state.n_points = 0
            if state.misses > int(coast_frames):
                rejected.append(tid)

        for tid in rejected:
            del self._tracks[tid]

        # ---- new tracks from unassigned measurements
        for j, meas in enumerate(measurements):
            if j in assigned_meas:
                continue
            if len(self._tracks) >= self.max_tracks:
                break
            state = _TrackState(self._next_id, meas, self.dt, self.cfg)
            state.n_points = extras[j]["n_points"]
            state.fitted = extras[j]["fitted"]
            self._tracks[self._next_id] = state
            self._next_id += 1

        return self.confirmed()

    def confirmed(self, use_velocity: bool = True) -> list[Track]:
        out = []
        for state in self._tracks.values():
            if state.hits < self.confirm_hits:
                continue
            pos = state.kf.position
            vel = state.kf.velocity if use_velocity else np.zeros(2)
            out.append(Track(id=state.id, pos=pos, vel=np.asarray(vel, dtype=float),
                             radius=self.radius, hits=state.hits, misses=state.misses,
                             sigma=state.kf.position_std, n_points=state.n_points,
                             fitted=state.fitted))
        return out
