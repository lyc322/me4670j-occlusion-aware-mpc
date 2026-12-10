"""Occlusion-aware risk model (Phase 5).

Two different geometric quantities are used, and they have different jobs:

``frontier``
    the *emergence boundary* - shadow cells that touch visible free space. This is where
    a hidden target can appear. It is what the controller reasons about.

``reachable set``
    everywhere a hidden target could have travelled to within ``h`` seconds
    (``OcclusionAnalysis.analyse``). Useful as an *exposure metric* for the report, but
    too pessimistic as a constraint: in a narrow aisle every passable point is within
    reach of shadow space, so "keep clear of everything reachable" freezes the robot.

Control layer of method C:

1. **Speed envelope** (the guide's braking law, extended with the closing motion of a
   hidden target):

       d_stop(v) = v*tau + v^2/(2a) + kappa*v_hidden*(tau + v/a)  <=  s_enter

   where ``s_enter`` is the *arc length along the predicted path* until the path enters
   the clearance band of the emergence boundary. Solving for ``v`` gives the highest
   speed at which the robot can still stop before a hidden target could reach its path.
   For ``kappa = 0`` this is the guide's ``v_max = sqrt(a^2 tau^2 + 2 a d) - a tau``.
   Only the forward distance counts: a blind corner *because* of the robot's own motion
   is what matters, while a wall face beside the robot is harmless.

2. **Clearance potential** - a soft quadratic cost on the distance between the predicted
   path and the emergence boundary. This is what makes the robot *prefer* the visible
   side of a blind corner instead of only slowing it down, and it can never deadlock the
   NLP (a cost, not a constraint).

The result is deliberately *not* a safety guarantee: it bounds only the worst case the
robot itself can handle, with a target-speed assumption ``v_hidden``.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def aperture_width(world, point, tangent, half_span: float = 2.5, step: float = 0.05,
                   radius: float = 0.0) -> float:
    """Free width of the corridor through ``point``, measured across ``tangent``.

    Used by the pre-observation behaviour: a 1.6 m doorway and an open room can have the
    same distance to the occlusion boundary but not the same "can I stop here and see
    something useful".  Walking both normals until the first obstacle is cheap and exact
    for the axis-aligned world.
    """
    tangent = np.asarray(tangent, dtype=float)
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-9:
        return 0.0
    tangent = tangent / norm
    normal = np.array([-tangent[1], tangent[0]])
    total = 0.0
    for sign in (1.0, -1.0):
        distance = 0.0
        while distance < half_span:
            probe = np.asarray(point, dtype=float) + sign * normal * (distance + step)
            if not world.is_static_free(probe, radius):
                break
            distance += step
        total += distance
    return total


class RiskModel:
    def __init__(self, risk_cfg: dict, robot_cfg: dict):
        self.v_hidden = float(risk_cfg["v_hidden"])
        self.kappa = float(risk_cfg["closing_fraction"])
        self.gap = float(risk_cfg["safety_gap"])
        self.clearance = float(risk_cfg["clearance_target"])
        self.horizon = float(risk_cfg["shadow_horizon"])
        self.reach_steps = int(risk_cfg["reach_steps"])
        self.min_vcap = float(risk_cfg["min_vcap"])
        self.hold_margin = float(risk_cfg.get("hold_margin", 0.8))
        self.hold_speed = float(risk_cfg.get("hold_speed", 0.12))
        self.commit_window = float(risk_cfg.get("commit_window", 1.8))
        self.block_radius = float(risk_cfg.get("block_radius", 1.2))
        self.block_timeout = float(risk_cfg.get("block_timeout", 3.0))
        # D2: reachability-driven risk and the pre-observation (peek) behaviour
        self.reach_margin = float(risk_cfg.get("reach_margin", 0.10))
        self.reach_min_vcap = float(risk_cfg.get("reach_min_vcap", 0.12))
        self.narrow_aperture = float(risk_cfg.get("narrow_aperture", 1.2))
        self.narrow_hold_margin = float(risk_cfg.get("narrow_hold_margin", 1.4))
        self.peek_time = float(risk_cfg.get("peek_time", 0.8))
        self.release_radius = float(risk_cfg.get("release_radius", 2.5))
        self._capped_since: float | None = None
        self._dt_hint = 0.1
        self._commit_until = -1e9
        self.a = float(robot_cfg["a_brake"])
        self.tau = float(robot_cfg["tau_delay"])
        self.v_max = float(robot_cfg["v_max"])
        self.r_robot = float(robot_cfg["robot_radius"])
        self.r_target = float(robot_cfg["target_radius"])

    # ------------------------------------------------------------ braking model
    def required_stop_distance(self, v: float) -> float:
        """Distance needed to stop from ``v`` (including the hidden-target closing)."""
        v = float(max(v, 0.0))
        return (v * self.tau + v * v / (2.0 * self.a)
                + self.kappa * self.v_hidden * (self.tau + v / self.a))

    def guide_stop_distance(self, v: float) -> float:
        """The guide's simplified law ``v*tau + v^2/(2a)`` (kappa = 0 case)."""
        v = float(max(v, 0.0))
        return v * self.tau + v * v / (2.0 * self.a)

    def braking_speed_cap(self, distance: float) -> float:
        """Invert :meth:`required_stop_distance` -> highest admissible speed."""
        d = max(float(distance), 0.0)
        A = 1.0 / (2.0 * self.a)
        B = self.tau + self.kappa * self.v_hidden / self.a
        C = self.kappa * self.v_hidden * self.tau - d
        disc = B * B - 4.0 * A * C
        if disc <= 0.0:
            return self.min_vcap
        v = (-B + np.sqrt(disc)) / (2.0 * A)
        return float(np.clip(v, self.min_vcap, self.v_max))

    def guide_speed_cap(self, distance: float) -> float:
        """Closed form of the guide: ``sqrt(a^2 tau^2 + 2 a d) - a tau``."""
        d = max(float(distance), 0.0)
        return float(np.clip(np.sqrt(self.a * self.a * self.tau * self.tau + 2.0 * self.a * d)
                             - self.a * self.tau, self.min_vcap, self.v_max))

    def reference_clearance(self) -> float:
        return self.r_robot + self.r_target

    # ------------------------------------------------------------- fields
    def frontier_field(self, analysis):
        """Distance to the emergence boundary + index of the nearest boundary cell."""
        state = analysis.state
        if state is None:
            state = analysis.analyse(analysis.world.start[:2] if hasattr(analysis.world, "start")
                                     else (0.0, 0.0), self.v_hidden, self.horizon,
                                     self.reach_steps)
        frontier = state["frontier"]
        if not frontier.any():
            return None
        dist, indices = ndimage.distance_transform_edt(~frontier, return_indices=True)
        return dist * analysis.res, indices

    def threat_for_point(self, analysis, field, point) -> tuple[float, np.ndarray]:
        """Distance and nearest emergence-boundary cell for a world point."""
        if field is None:
            return 1e3, np.asarray(point, dtype=float)
        dist, (ii, jj) = field
        i, j = analysis.cell_index(point)
        return float(dist[i, j]), np.array([(ii[i, j] + 0.5) * analysis.res,
                                            (jj[i, j] + 0.5) * analysis.res])

    def horizon_threats(self, analysis, predicted_xy: np.ndarray, field):
        """Per-step distance to / nearest cell of the emergence boundary."""
        n_steps = predicted_xy.shape[1]
        centres = np.zeros((2, n_steps))
        dists = np.full(n_steps, 1e3)
        if field is None:
            return dists, centres
        for k in range(n_steps):
            d, c = self.threat_for_point(analysis, field, predicted_xy[:, k])
            dists[k] = d
            centres[:, k] = c
        return dists, centres

    # ------------------------------------------------------- speed envelope
    def reset(self) -> None:
        self._commit_until = -1e9
        self._capped_since = None

    def speed_envelope(self, analysis, predicted_xy: np.ndarray, v_prev: float,
                       dt: float, horizon: int, now: float = 0.0,
                       blocked: bool = False, escape: bool = False,
                       commit_speed: float | None = None,
                       risk_mode: str = "shadow", hold_margin: float | None = None,
                       peek_time: float = 0.0, peek_elapsed: float = 0.0) -> dict:
        """Per-step speed cap profile for the next ``horizon`` MPC steps.

        ``risk_mode="shadow"`` (C/D1) inverts the guide's braking law at the distance to
        the **occlusion boundary** of each predicted step - a proxy for "a hidden target
        could come from there".  ``risk_mode="reach"`` (D2) inverts it at the distance to
        the **time-indexed reachable set** instead: at step k the hidden target has had
        k*dt seconds, so the constraint is physical (how fast could it actually be here)
        rather than geometric (how far is the nearest shadow).

        ``hold_margin`` overrides the configured stand-off (the pre-observation behaviour
        holds further back when the opening is narrow), and ``peek_time`` forces the
        robot to stay stopped that long before the commit window may open.
        """
        n = int(horizon)
        self._dt_hint = float(dt)
        field = self.frontier_field(analysis)
        state = analysis.state
        shadow = state["d_shadow"] if state is not None else None
        out = {"cap": np.full(n, self.v_max), "dists": np.full(n + 1, 1e3),
               "centres": np.zeros((2, n + 1)), "raw": np.full(n + 1, self.v_max),
               "s_enter": None, "committed": False, "capped": False, "peek_left": 0.0,
               "risk_mode": risk_mode}
        if field is None and shadow is None:
            return out
        if field is not None:
            _, centres = self.horizon_threats(analysis, predicted_xy, field)
            out["centres"] = centres

        hold = self.hold_margin if hold_margin is None else float(hold_margin)
        if risk_mode == "reach":
            if state is None:
                return out
            dists = self.reach_distances(analysis, predicted_xy)
            clearance = self.reference_clearance() + self.reach_margin + hold
        else:
            if shadow is None:
                return out
            dists = np.array([float(analysis.sample_field(shadow, predicted_xy[:, k])[0])
                              for k in range(n + 1)])
            clearance = self.reference_clearance() + self.gap + hold
        out["dists"] = dists
        out["clearance_used"] = clearance

        avail = dists - clearance
        raw = np.array([self.braking_speed_cap(d) for d in avail])
        out["raw"] = raw
        out["s_enter"] = float(avail[0]) if avail[0] < 0.0 else None
        k = np.arange(n) + 1
        cap = np.maximum(raw[:n], v_prev - k * self.a * dt)
        out["capped"] = bool(cap.max() < self.hold_speed)
        floor = self.reach_min_vcap if risk_mode == "reach" else self.min_vcap

        if out["capped"]:
            if self._capped_since is None:
                self._capped_since = float(now)
        else:
            self._capped_since = None
        if peek_time > 0.0:
            # ``peek_elapsed`` is how long the robot has *actually* been standing still
            # (measured from the applied command by the caller), not how long the cap has
            # been low - a low cap can hold the robot at 0.12 m/s, which is not "looked".
            out["peek_left"] = max(0.0, float(peek_time) - float(peek_elapsed))
        else:
            out["peek_left"] = 0.0

        if now < self._commit_until:
            out["committed"] = True
            out["cap"] = np.full(n, self.v_max)
            return out
        if out["capped"] and (not blocked or escape) and out["peek_left"] <= 1e-9:
            # stopped outside a blind corner, nothing in sight, and (if the opening is
            # narrow) the look has lasted long enough -> commit to cross
            self._commit_until = now + self.commit_window
            out["committed"] = True
            speed = self.v_max if commit_speed is None else min(float(commit_speed),
                                                               self.v_max)
            out["cap"] = np.full(n, speed)
            return out
        out["cap"] = np.clip(cap, floor, self.v_max)
        return out

    # ------------------------------------------------------------ diagnostics
    def path_risk_overlap(self, analysis, predicted_xy: np.ndarray, fields) -> float:
        """Fraction of the predicted horizon already inside the reachable set."""
        if not fields or predicted_xy.shape[1] == 0:
            return 0.0
        n_fields = len(fields)
        horizon = predicted_xy.shape[1] - 1
        limit = self.reference_clearance() + self.gap
        hits = 0
        for k in range(horizon + 1):
            idx = min(int(round(k * (n_fields - 1) / max(horizon, 1))), n_fields - 1)
            field = fields[idx]
            if field is None:
                continue
            d, _ = self.threat_for_point(analysis, field, predicted_xy[:, k])
            if d < limit:
                hits += 1
        return hits / float(horizon + 1)

    def reach_fields(self, analysis):
        """Per-sampled-step (distance, nearest cell) fields of the reachable sets.

        Cached on the analysis object: the simulator needs the same fields for the
        ``risk_overlap`` metric, and D2 needs them for the speed envelope, so the nine
        EDT calls per cycle are paid once.
        """
        state = analysis.state
        if state is None:
            return []
        cached = getattr(analysis, "_reach_fields_cache", None)
        if cached is not None and cached[0] is state:
            return cached[1]
        fields = []
        for mask in state["reach_masks"]:
            if not mask.any():
                fields.append(None)
                continue
            dist, indices = ndimage.distance_transform_edt(~mask, return_indices=True)
            fields.append((dist * analysis.res, indices))
        analysis._reach_fields_cache = (state, fields)
        return fields

    def reach_distances(self, analysis, predicted_xy: np.ndarray,
                        dt: float | None = None) -> np.ndarray:
        """Distance from each predicted step to the hidden target's reachable set.

        At prediction step ``k`` the hidden target has had ``k*dt`` seconds to travel, so
        the relevant set is the reachable mask for that time, not the union over the
        horizon - the union would freeze the robot in every narrow aisle.
        """
        state = analysis.state
        n = predicted_xy.shape[1]
        if state is None or not state.get("reach_masks"):
            return np.full(n, 1e3)
        fields = self.reach_fields(analysis)
        times = np.asarray(state.get("reach_times", []), dtype=float)
        out = np.full(n, 1e3)
        for k in range(n):
            t_ahead = k * (self._dt_hint if dt is None else float(dt))
            j = 0 if times.size == 0 else int(np.searchsorted(times, t_ahead, side="left"))
            j = min(max(j, 0), max(len(fields) - 1, 0))
            field = fields[j] if j < len(fields) else None
            if field is None:
                continue
            out[k] = self.threat_for_point(analysis, field, predicted_xy[:, k])[0]
        return out


