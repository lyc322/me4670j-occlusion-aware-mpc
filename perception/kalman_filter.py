"""Constant-velocity Kalman filter for a tracked dynamic obstacle (Phase 4).

State ``z = [px, py, vx, vy]`` with a discrete white-noise-acceleration model. The
position covariance is used by the predictive controller to inflate the obstacle radius
when the estimate is uncertain (e.g. right after a re-detection).
"""
from __future__ import annotations

import numpy as np


class ConstantVelocityKF:
    def __init__(self, dt: float, q_pos: float = 0.02, q_vel: float = 0.5,
                 r_meas: float = 0.04, v_prior: float = 1.0):
        dt = float(dt)
        self.dt = dt
        self.F = np.eye(4)
        self.F[0, 2] = dt
        self.F[1, 3] = dt
        self.H = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 1.0, 0.0, 0.0]])
        self.Q = np.diag([q_pos ** 2, q_pos ** 2, q_vel ** 2, q_vel ** 2]) * dt
        self.R = np.eye(2) * (r_meas ** 2)
        self.x = np.zeros(4)
        self.P = np.diag([r_meas ** 2, r_meas ** 2, v_prior ** 2, v_prior ** 2])
        self.initialised = False

    # ------------------------------------------------------------------ model
    def init_state(self, position, velocity=(0.0, 0.0)) -> None:
        self.x = np.array([float(position[0]), float(position[1]),
                           float(velocity[0]), float(velocity[1])])
        self.P = np.diag([0.05 ** 2, 0.05 ** 2, 0.8 ** 2, 0.8 ** 2])
        self.initialised = True

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, position) -> None:
        z = np.asarray(position, dtype=float).reshape(2)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.initialised = True

    # ------------------------------------------------------------- accessors
    @property
    def position(self) -> np.ndarray:
        return self.x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[2:].copy()

    @property
    def position_std(self) -> float:
        """Largest 1-sigma position uncertainty (m)."""
        return float(np.sqrt(max(np.linalg.eigvalsh(self.P[:2, :2]).max(), 0.0)))

    def predict_ahead(self, steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean/covariance of the position after ``steps`` constant-velocity steps."""
        F = np.linalg.matrix_power(self.F, max(int(steps), 0))
        mean = (F @ self.x)[:2]
        cov = (F @ self.P @ F.T)[:2, :2]
        return mean, cov
