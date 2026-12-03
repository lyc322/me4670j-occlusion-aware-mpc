"""Nonlinear MPC with CasADi/IPOPT (Phases 1, 2, 3, 4 and 5).

The same NLP is built once and re-solved at 10 Hz with a shifted warm start. It contains

* the differential-drive prediction model (Euler, dt = 0.1 s),
* hard input bounds and a hard longitudinal acceleration limit,
* soft static-obstacle constraints (rectangles, rounded-rect distance),
* soft dynamic-obstacle constraints (circles at their predicted positions),
* an occlusion-risk *clearance cost* (method C only, a cost and not a constraint, so a
  narrow aisle can never deadlock the NLP),
* a reference-tracking cost against an arc-length parameterised reference plus a
  terminal docking cost.

The speed envelope of method C is imposed as a hard, rate-limited per-step bound on the
longitudinal input; the caller builds a profile that is always reachable given the
acceleration limit, so the bound cannot make the problem infeasible.

All constraints that could become infeasible are soft (slack variables with a linear
plus quadratic penalty), so a failed solve never destroys the controller: the caller
still gets a status and can fall back to braking.
"""
from __future__ import annotations

import time

import casadi as ca
import numpy as np


class MPC:
    def __init__(self, mpc_cfg: dict, robot_cfg: dict, risk_clearance: bool = True):
        self.cfg = mpc_cfg
        self.N = int(mpc_cfg["N"])
        self.dt = float(robot_cfg["dt"])
        self.v_max = float(robot_cfg["v_max"])
        self.v_min = float(robot_cfg["v_min"])
        self.w_max = float(robot_cfg["w_max"])
        self.a_brake = float(robot_cfg["a_brake"])
        self.robot_radius = float(robot_cfg["robot_radius"])
        self.target_radius = float(robot_cfg["target_radius"])

        weights = mpc_cfg["weights"]
        self.w_pos = float(weights["pos"])
        self.w_head = float(weights["heading_step"])
        self.w_u = float(weights["control"])
        self.w_du = float(weights["control_change"])
        self.w_term_pos = float(weights["terminal_pos"])
        self.w_term_head = float(weights["terminal_heading"])
        self.w_risk_clear = float(weights["risk_clearance"])

        slack = mpc_cfg["slack"]
        self.w_sq_s = float(slack["static_quad"])
        self.w_lin_s = float(slack["static_lin"])
        self.w_sq_d = float(slack["dynamic_quad"])
        self.w_lin_d = float(slack["dynamic_lin"])

        self.margin_static = float(mpc_cfg["margins"]["static"])
        self.margin_dynamic = float(mpc_cfg["margins"]["dynamic"])
        self.risk_band = float(mpc_cfg["margins"].get("risk", 0.55))

        slots = mpc_cfg["slots"]
        self.M_RECT = int(slots["static_rects"])
        self.M_OBS = int(slots["obstacles"])
        self.M_RISK = int(slots["risk"])
        self.use_risk = bool(risk_clearance)

        solver_cfg = mpc_cfg["solver"]
        self.solver_opts = {
            "max_iter": int(solver_cfg["max_iter"]),
            "tol": float(solver_cfg["tol"]),
            "print_level": int(solver_cfg["print_level"]),
            "sb": "yes",
            "warm_start_init_point": "yes",
            "warm_start_bound_push": 1e-8,
            "mu_init": 1e-3,
        }
        self._build()
        self.last_solution: tuple[np.ndarray, np.ndarray] | None = None
        self.n_failures = 0
        self.n_solves = 0
        self.solve_times: list[float] = []

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        N = self.N
        opti = self.opti = ca.Opti()
        self.X = opti.variable(3, N + 1)
        self.U = opti.variable(2, N)
        self.S_rect = opti.variable(self.M_RECT, N)
        self.S_obs = opti.variable(self.M_OBS, N)

        self.p_x0 = opti.parameter(3)
        self.p_prev = opti.parameter(2)
        self.p_ref_xy = opti.parameter(2, N + 1)
        self.p_ref_th = opti.parameter(N + 1)
        self.p_rect = opti.parameter(4, self.M_RECT)
        self.p_obs = opti.parameter(2 * self.M_OBS, N)      # per-slot stacked rows
        self.p_obs_r = opti.parameter(self.M_OBS)
        self.p_risk = opti.parameter(2 * self.M_RISK, N + 1)
        self.p_vcap = opti.parameter(N)

        X, U = self.X, self.U
        opti.subject_to(X[:, 0] == self.p_x0)

        # ---- dynamics + input limits + longitudinal acceleration limit
        dt = self.dt
        acc_step = self.a_brake * dt
        opti.subject_to(opti.bounded(self.v_min, U[0, :], self.v_max))
        opti.subject_to(opti.bounded(-self.w_max, U[1, :], self.w_max))
        opti.subject_to(U[0, 0] - self.p_prev[0] <= acc_step)
        opti.subject_to(self.p_prev[0] - U[0, 0] <= acc_step)
        opti.subject_to(U[1, 0] - self.p_prev[1] <= self.w_max * 4.0 * dt)
        opti.subject_to(self.p_prev[1] - U[1, 0] <= self.w_max * 4.0 * dt)
        for k in range(N):
            opti.subject_to(U[0, k] <= self.p_vcap[k])

        cost = 0
        prev_u = self.p_prev
        for k in range(N):
            x, y, th = X[0, k], X[1, k], X[2, k]
            v, w = U[0, k], U[1, k]
            nxt = ca.vertcat(x + dt * v * ca.cos(th), y + dt * v * ca.sin(th), th + dt * w)
            opti.subject_to(X[:, k + 1] == nxt)
            if k >= 1:
                opti.subject_to(U[0, k] - U[0, k - 1] <= acc_step)
                opti.subject_to(U[0, k - 1] - U[0, k] <= acc_step)

            # ---- cost
            cost += self.w_pos * ca.sumsqr(X[:2, k] - self.p_ref_xy[:, k])
            cost += self.w_head * (1.0 - ca.cos(X[2, k] - self.p_ref_th[k]))
            cost += self.w_u * ca.sumsqr(U[:, k])
            du = U[:, k] - (prev_u if k == 0 else U[:, k - 1])
            cost += self.w_du * ca.sumsqr(du)
            prev_u = U[:, k]

        cost += self.w_term_pos * ca.sumsqr(X[:2, N] - self.p_ref_xy[:, N])
        cost += self.w_term_head * (1.0 - ca.cos(X[2, N] - self.p_ref_th[N]))

        # ---- soft static-obstacle constraints (rounded rectangle distance)
        lim_static = self.robot_radius + self.margin_static
        for s in range(self.M_RECT):
            cx, cy, hx, hy = (self.p_rect[0, s], self.p_rect[1, s],
                              self.p_rect[2, s], self.p_rect[3, s])
            for k in range(N + 1):
                dx = ca.fabs(X[0, k] - cx) - hx
                dy = ca.fabs(X[1, k] - cy) - hy
                dist = ca.sqrt(ca.fmax(dx, 0.0) ** 2 + ca.fmax(dy, 0.0) ** 2 + 1e-12)
                slack = self.S_rect[s, min(k, N - 1)]
                opti.subject_to(dist + slack >= lim_static)
                cost += self.w_sq_s * slack ** 2 + self.w_lin_s * slack

        # ---- soft dynamic-obstacle constraints
        for s in range(self.M_OBS):
            r_safe = self.robot_radius + self.p_obs_r[s] + self.margin_dynamic
            for k in range(N):
                ox = self.p_obs[2 * s + 0, k]
                oy = self.p_obs[2 * s + 1, k]
                dist = ca.sqrt((X[0, k] - ox) ** 2 + (X[1, k] - oy) ** 2 + 1e-12)
                slack = self.S_obs[s, k]
                opti.subject_to(dist + slack >= r_safe)
                cost += self.w_sq_d * slack ** 2 + self.w_lin_d * slack

        # ---- occlusion-risk clearance potential (method C)
        if self.use_risk:
            for s in range(self.M_RISK):
                for k in range(N + 1):
                    cx = self.p_risk[2 * s + 0, k]
                    cy = self.p_risk[2 * s + 1, k]
                    dist = ca.sqrt((X[0, k] - cx) ** 2 + (X[1, k] - cy) ** 2 + 1e-12)
                    excess = ca.fmax(0.0, self.risk_band - dist)
                    cost += self.w_risk_clear * excess ** 2

        opti.subject_to(opti.bounded(0, self.S_rect, 1e6))
        opti.subject_to(opti.bounded(0, self.S_obs, 1e6))
        opti.minimize(cost)
        opti.solver("ipopt", {"print_time": False,
                              "error_on_fail": False}, self.solver_opts)

    # ---------------------------------------------------------------- interface
    def set_reference(self, ref_xy: np.ndarray, ref_th: np.ndarray) -> None:
        self.opti.set_value(self.p_ref_xy, np.asarray(ref_xy, dtype=float))
        self.opti.set_value(self.p_ref_th, np.asarray(ref_th, dtype=float).reshape(-1))

    def set_static_rects(self, rect_params: np.ndarray) -> None:
        """``rect_params`` rows are (cx, cy, hx, hy); unused slots are parked far away."""
        arr = np.tile(np.array([[1e3, 1e3, 0.0, 0.0]]), (self.M_RECT, 1))
        rp = np.asarray(rect_params, dtype=float).reshape(-1, 4)
        if rp.shape[0]:
            n = min(rp.shape[0], self.M_RECT)
            arr[:n] = rp[:n]
        self.opti.set_value(self.p_rect, arr.T)

    def set_obstacles(self, obs_steps: np.ndarray, radii: np.ndarray) -> None:
        """``obs_steps`` is (M, 2, N) with per-step predicted positions."""
        vals = np.full((2 * self.M_OBS, self.N), 1e3)
        rad = np.ones(self.M_OBS)
        obs_steps = np.asarray(obs_steps, dtype=float)
        if obs_steps.size:
            m = min(obs_steps.shape[0], self.M_OBS)
            for s in range(m):
                vals[2 * s:2 * s + 2, :] = obs_steps[s]
            rad[:m] = np.asarray(radii, dtype=float)[:m]
        self.opti.set_value(self.p_obs, vals)
        self.opti.set_value(self.p_obs_r, rad)

    def set_risk(self, centres: np.ndarray | None) -> None:
        """``centres`` is (M_RISK, 2, N+1); ``None`` parks the risk cost far away."""
        vals = np.full((2 * self.M_RISK, self.N + 1), 1e3)
        if centres is not None:
            centres = np.asarray(centres, dtype=float)
            m = min(centres.shape[0], self.M_RISK)
            for s in range(m):
                vals[2 * s:2 * s + 2, :] = centres[s]
        self.opti.set_value(self.p_risk, vals)

    def set_speed_cap(self, cap: np.ndarray | None) -> None:
        vals = np.full(self.N, self.v_max)
        if cap is not None:
            vals = np.clip(np.asarray(cap, dtype=float).reshape(-1)[:self.N],
                           self.min_cap(), self.v_max)
            if vals.size < self.N:
                vals = np.concatenate([vals, np.full(self.N - vals.size, self.v_max)])
        self.opti.set_value(self.p_vcap, vals)

    def min_cap(self) -> float:
        return 0.02

    # -------------------------------------------------------------------- solve
    def solve(self, state, ref_xy, ref_th, prev_u, rect_params, obs_steps,
              radii, risk_centres=None, v_cap=None) -> dict:
        state = np.asarray(state, dtype=float).reshape(3)
        self.opti.set_value(self.p_x0, state)
        self.opti.set_value(self.p_prev, np.asarray(prev_u, dtype=float).reshape(2))
        self.set_reference(ref_xy, ref_th)
        self.set_static_rects(rect_params)
        self.set_obstacles(obs_steps, radii)
        self.set_risk(risk_centres if self.use_risk else None)
        self.set_speed_cap(v_cap if self.use_risk else None)

        if self.last_solution is None:
            self.opti.set_initial(self.X, np.tile(state[:, None], (1, self.N + 1)))
            self.opti.set_initial(self.U, 0)
        else:
            x_prev, u_prev = self.last_solution
            x_guess = np.column_stack((x_prev[:, 1:], x_prev[:, -1]))
            x_guess[:, 0] = state
            u_guess = np.column_stack((u_prev[:, 1:], u_prev[:, -1]))
            self.opti.set_initial(self.X, x_guess)
            self.opti.set_initial(self.U, u_guess)
        self.opti.set_initial(self.S_rect, 0)
        self.opti.set_initial(self.S_obs, 0)

        t0 = time.perf_counter()
        status = "ok"
        try:
            sol = self.opti.solve()
            x = sol.value(self.X)
            u = sol.value(self.U)
            slacks = {
                "static_max": float(np.max(sol.value(self.S_rect))),
                "dynamic_max": float(np.max(sol.value(self.S_obs))),
                "cost": float(sol.value(self.opti.f)),
            }
            self.last_solution = (x, u)
        except RuntimeError as exc:
            status = "fail"
            self.n_failures += 1
            x = None
            u = None
            slacks = {"error": str(exc).splitlines()[0] if str(exc) else "RuntimeError"}
        elapsed = time.perf_counter() - t0
        self.n_solves += 1
        self.solve_times.append(elapsed)
        return {"u": None if u is None else u[:, 0].copy(),
                "X": x,
                "U": u,
                "status": status,
                "seconds": elapsed,
                "slacks": slacks}

    # ------------------------------------------------------------------ helpers
    def reset(self) -> None:
        self.last_solution = None

    @property
    def mean_solve_ms(self) -> float:
        return 1000.0 * float(np.mean(self.solve_times)) if self.solve_times else 0.0

    @property
    def p95_solve_ms(self) -> float:
        return 1000.0 * float(np.percentile(self.solve_times, 95)) if self.solve_times else 0.0

