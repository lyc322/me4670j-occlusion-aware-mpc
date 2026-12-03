"""Final docking supervisor (guide section 04 / 4.4).

The MPC already tracks a reference that saturates at the dock pose, so the approach
converges by itself. This module adds the three pieces a docking *controller* needs on
top of a regulator:

* a distance-dependent reference speed (slow, precise final approach),
* a settle-and-hold action (once the pose is inside the acceptance band, command zero
  velocity instead of dithering around the desired pose),
* the shared acceptance test used by every method and by the experiments.

The acceptance values come from the guide:
``pos err < 5 cm``, ``heading err < 5 deg``, ``|v| < 0.05 m/s``, ``|w| < 0.1 rad/s``.
"""
from __future__ import annotations

import numpy as np

from simulation.robot import wrap_angle


class DockController:
    def __init__(self, robot_cfg: dict):
        self.robot_cfg = robot_cfg
        d = robot_cfg["docking"]
        self.pre_dock = float(d["pre_dock_distance"])
        self.pos_tol = float(d["pos_tol"])
        self.head_tol = np.deg2rad(float(d["heading_tol_deg"]))
        self.speed_tol = float(d["speed_tol"])
        self.yaw_rate_tol = float(d["yaw_rate_tol"])
        self.max_steps = int(d["max_steps"])
        self.v_max = float(robot_cfg["v_max"])

    # ------------------------------------------------------------------ speeds
    def reference_speed(self, distance: float) -> float:
        """Reference speed for the arc-length sampler: slow down near the dock."""
        d = max(float(distance), 0.0)
        return float(np.clip(0.9 * d, 0.10, self.v_max))

    # ------------------------------------------------------------------ actions
    def settle(self, state, control, goal) -> tuple[bool, np.ndarray]:
        """True + zero control when the robot is already inside the acceptance band."""
        err = self._errors(np.asarray(state, dtype=float), goal)
        control = np.asarray(control, dtype=float)
        if (err["pos_err"] < 0.9 * self.pos_tol
                and err["head_err"] < 0.9 * self.head_tol
                and abs(control[0]) < 0.15 and abs(control[1]) < 0.5):
            return True, np.zeros(2)
        return False, control

    # ---------------------------------------------------------------- checking
    def errors(self, state, goal=None) -> dict:
        state = np.asarray(state, dtype=float)
        return self._errors(state, goal)

    def _errors(self, state: np.ndarray, goal) -> dict:
        if goal is None:
            return {"pos_err": 1e3, "head_err": np.pi}
        goal = np.asarray(goal, dtype=float)
        delta = state[:2] - goal[:2]
        return {"pos_err": float(np.linalg.norm(delta)),
                "head_err": float(abs(wrap_angle(state[2] - goal[2])))}

    def check(self, state, control, goal) -> dict:
        """Full acceptance check (the goal test shared by all methods)."""
        err = self._errors(np.asarray(state, dtype=float), goal)
        control = np.asarray(control, dtype=float)
        speed_ok = abs(control[0]) < self.speed_tol
        yaw_ok = abs(control[1]) < self.yaw_rate_tol
        pos_ok = err["pos_err"] < self.pos_tol
        head_ok = err["head_err"] < self.head_tol
        return {"pos_err": err["pos_err"],
                "head_err": err["head_err"],
                "head_err_deg": float(np.rad2deg(err["head_err"])),
                "v": float(control[0]),
                "w": float(control[1]),
                "pos_ok": bool(pos_ok),
                "head_ok": bool(head_ok),
                "speed_ok": bool(speed_ok),
                "yaw_ok": bool(yaw_ok),
                "docked": bool(pos_ok and head_ok and speed_ok and yaw_ok)}
