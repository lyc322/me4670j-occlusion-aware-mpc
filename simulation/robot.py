"""Differential-drive kinematic model and docking acceptance test (Phase 1)."""
from __future__ import annotations

import numpy as np


def wrap_angle(angle):
    """Wrap to (-pi, pi]; works for scalars and arrays."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def angle_error(a, b):
    """Shortest signed difference ``a - b``."""
    return wrap_angle(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))


class Robot:
    """Discrete-time unicycle: x+ = x + v cos(th) dt, y+ = y + v sin(th) dt, th+ = th + w dt."""

    def __init__(self, cfg: dict):
        self.dt = float(cfg["dt"])
        self.v_max = float(cfg["v_max"])
        self.v_min = float(cfg.get("v_min", -0.25))
        self.w_max = float(cfg["w_max"])
        self.radius = float(cfg["robot_radius"])
        self.a_brake = float(cfg.get("a_brake", 0.5))
        self.tau_delay = float(cfg.get("tau_delay", 0.3))
        dock_cfg = cfg["docking"]
        self.pos_tol = float(dock_cfg["pos_tol"])
        self.heading_tol = np.deg2rad(float(dock_cfg["heading_tol_deg"]))
        self.speed_tol = float(dock_cfg["speed_tol"])
        self.yaw_rate_tol = float(dock_cfg["yaw_rate_tol"])
        self.pre_dock_distance = float(dock_cfg["pre_dock_distance"])
        self.max_steps = int(dock_cfg["max_steps"])

    # ------------------------------------------------------------------ model
    def step(self, state, control):
        x, y, theta = np.asarray(state, dtype=float)
        v, w = np.asarray(control, dtype=float)
        dt = self.dt
        return np.array([x + dt * v * np.cos(theta),
                         y + dt * v * np.sin(theta),
                         float(wrap_angle(theta + dt * w))])

    def clip_control(self, control, v_cap: float | None = None) -> np.ndarray:
        v_hi = self.v_max if v_cap is None else float(min(self.v_max, max(0.0, v_cap)))
        v = float(np.clip(control[0], self.v_min, v_hi))
        w = float(np.clip(control[1], -self.w_max, self.w_max))
        return np.array([v, w])

    # ------------------------------------------------------------- acceptance
    def pose_error(self, state, goal) -> tuple[float, float]:
        """Return (position error [m], heading error [rad])."""
        state = np.asarray(state, dtype=float)
        goal = np.asarray(goal, dtype=float)
        return (float(np.linalg.norm(state[:2] - goal[:2])),
                float(abs(angle_error(state[2], goal[2]))))

    def docked(self, state, control, goal) -> bool:
        pos_err, head_err = self.pose_error(state, goal)
        control = np.asarray(control, dtype=float)
        return bool(pos_err < self.pos_tol
                    and head_err < self.heading_tol
                    and abs(control[0]) < self.speed_tol
                    and abs(control[1]) < self.yaw_rate_tol)
