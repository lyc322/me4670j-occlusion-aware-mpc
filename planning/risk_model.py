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

    def speed_envelope(self, analysis, predicted_xy: np.ndarray, v_prev: float,
                       dt: float, horizon: int, now: float = 0.0,
                       blocked: bool = False, escape: bool = False,
                       commit_speed: float | None = None) -> dict:
        """Per-step speed cap profile for the next ``horizon`` MPC steps.

        For every predicted step ``k`` the guide's braking law is inverted at the
        clearance to the occlusion boundary of that step: the robot may only drive as
        fast as it can still stop before a hidden target could reach its path there.
        The profile is relaxed to what the acceleration limit can actually reach from
        ``v_prev`` (so it can be imposed as a hard bound), and uses a *peek-and-go*
        policy instead of a permanent floor: once the envelope has brought the robot to
        a stop outside a blind corner and nothing is tracked nearby, a short commit
        window opens and the robot crosses quickly (short exposure) instead of creeping
        through the danger zone - creeping maximises the time it could be hit.
        """
        n = int(horizon)
        field = self.frontier_field(analysis)
        shadow = analysis.state["d_shadow"] if analysis.state is not None else None
        out = {"cap": np.full(n, self.v_max), "dists": np.full(n + 1, 1e3),
               "centres": np.zeros((2, n + 1)), "raw": np.full(n + 1, self.v_max),
               "s_enter": None, "committed": False, "capped": False}
        if field is None and shadow is None:
            return out
        if field is not None:
            _, centres = self.horizon_threats(analysis, predicted_xy, field)
            out["centres"] = centres
        if shadow is None:
            return out
        dists = np.array([float(analysis.sample_field(shadow, predicted_xy[:, k])[0])
                          for k in range(n + 1)])
        out["dists"] = dists

        avail = dists - self.reference_clearance() - self.gap - self.hold_margin
        raw = np.array([self.braking_speed_cap(d) for d in avail])
        out["raw"] = raw
        out["s_enter"] = float(avail[0]) if avail[0] < 0.0 else None
        k = np.arange(n) + 1
        cap = np.maximum(raw[:n], v_prev - k * self.a * dt)
        out["capped"] = bool(cap.max() < self.hold_speed)

        if now < self._commit_until:
            out["committed"] = True
            out["cap"] = np.full(n, self.v_max)
            return out
        if out["capped"] and (not blocked or escape):
            # stopped outside a blind corner with nothing in sight -> commit to cross.
            # ``escape`` (D1) overrides the block when something is closing from behind:
            # driving away from a target that is already inside the hold zone is better
            # than waiting at 0.05 m/s until it arrives.
            self._commit_until = now + self.commit_window
            out["committed"] = True
            speed = self.v_max if commit_speed is None else min(float(commit_speed),
                                                               self.v_max)
            out["cap"] = np.full(n, speed)
            return out
        out["cap"] = np.clip(cap, self.min_vcap, self.v_max)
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
        """Per-sampled-step (distance, nearest cell) fields of the reachable sets."""
        state = analysis.state
        if state is None:
            return []
        fields = []
        for mask in state["reach_masks"]:
            if not mask.any():
                fields.append(None)
                continue
            dist, indices = ndimage.distance_transform_edt(~mask, return_indices=True)
            fields.append((dist * analysis.res, indices))
        return fields


