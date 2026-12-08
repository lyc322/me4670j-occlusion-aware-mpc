"""Closed-loop simulator: LiDAR -> tracking -> occlusion analysis -> MPC -> robot.

This is the ``update()`` loop of the guide (section 02) with the exact same interfaces
for all three methods; only the prediction / risk layer differs:

===========  ==================  ==================  =====================
method       obstacle memory     velocity            occlusion reasoning
===========  ==================  ==================  =====================
A reactive   current frame only  frozen at ``t``      none
B predictive coasting 0.6-0.8 s  Kalman filter        none
C occlusion  coasting 0.6-0.8 s  Kalman filter        speed envelope + clearance
===========  ==================  ==================  =====================

The simulator is also the measurement instrument: it logs every control cycle (pose,
command, solve time, solver status, clearance, risk exposure) and evaluates the metrics
of the guide (docking success, time, path length, final pose error, collisi
statistics).
"""
from __future__ import annotations

import numpy as np
from time import perf_counter

from configs import configs
from perception.occlusion import OcclusionAnalysis
from perception.tracker import Tracker
from planning.docking import DockController
from planning.global_planner import GlobalPlanner
from planning.mpc import MPC
from planning.risk_model import RiskModel
from simulation.dynamic_obstacle import TargetSet
from simulation.lidar import Lidar
from simulation.robot import Robot, wrap_angle
from simulation.world import World


def method_profile(cfg: dict, key: str) -> dict:
    methods = cfg["methods"]
    if key not in methods:
        raise KeyError(f"unknown method '{key}'; available: {sorted(methods)}")
    base = {"name": methods[key].get("name", key), "use_velocity": True,
            "coast_frames": 6, "occlusion": False,
            "speed_envelope": False, "risk_clearance": False}
    base.update(methods[key])
    return base


class ClosedLoopSimulator:
    def __init__(self, scenario, method: str = "C", overrides: dict | None = None,
                 seed: int = 0, record: bool = False):
        self.scenario = scenario
        self.cfg = scenario.config(overrides)
        self.method_key = method
        self.profile = method_profile(self.cfg, method)
        self.seed = int(seed)
        self.record = bool(record)
        self.rng = np.random.default_rng(seed)

        robot_cfg = self.cfg["robot"]
        self.robot = Robot(robot_cfg)
        self.world = World(self.cfg["map"], robot_cfg["robot_radius"],
                           robot_cfg["target_radius"])
        self.lidar = Lidar(self.cfg["perception"]["lidar"], self.world,
                           robot_cfg["robot_radius"])
        self.tracker = Tracker(self.cfg["perception"]["tracker"], self.world,
                               robot_cfg["target_radius"], robot_cfg["dt"])
        self.occlusion = OcclusionAnalysis(self.world, self.cfg["perception"]["occlusion"],
                                           robot_cfg["robot_radius"],
                                           robot_cfg["target_radius"])
        self.risk = RiskModel(self.cfg["risk"], robot_cfg)
        self.mpc = MPC(self.cfg["mpc"], robot_cfg)
        self.dock = DockController(robot_cfg)
        self.targets = TargetSet.from_specs(scenario.targets,
                                            robot_cfg["target_radius"])
        self.planner = GlobalPlanner(self.world, robot_cfg["robot_radius"], 0.05, 0.06)
        self._blocked_since = None
        self.path = self.planner.plan(self.world.start, self.world.dock,
                                      robot_cfg["docking"]["pre_dock_distance"])

    # --------------------------------------------------------------- prediction
    def _predicted_xy(self, state: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
        """Where the controlled robot is expected to be (previous plan, else reference)."""
        if self.mpc.last_solution is not None:
            x_prev = self.mpc.last_solution[0]
            guess = np.column_stack((x_prev[:, 1:], x_prev[:, -1]))
            guess[:, 0] = state
            return guess[:2, :].copy()
        return np.asarray(ref_xy, dtype=float).copy()

    def _obstacle_steps(self, tracks, n_steps: int, dt: float) -> np.ndarray:
        m = len(tracks)
        out = np.zeros((m, 2, n_steps))
        if m == 0:
            return out
        k = np.arange(n_steps)[None, None, :] * dt
        pos = np.array([t.pos for t in tracks])[:, :, None]
        vel = np.array([t.vel for t in tracks])[:, :, None]
        if not self.profile["use_velocity"]:
            vel = np.zeros_like(vel)
        return pos + vel * k

    # --------------------------------------------------------------------- run
    def run(self, verbose: bool = False, supervisor=None, risk_diagnostics: bool = True,
            command_filter=None) -> dict:
        robot = self.robot
        dt = robot.dt
        cfg = self.cfg
        state = np.asarray(self.world.start, dtype=float)
        dock = np.asarray(self.world.dock, dtype=float)
        max_steps = min(int(self.dock.max_steps), int(getattr(self.scenario, "max_steps", 1e9)))
        pre_dock = self.dock.pre_dock

        last_u = np.zeros(2)
        fail_streak = 0
        collide = []
        min_clear_target = 1e3
        min_clear_static = 1e3
        collisions = []
        collision_speed = None
        log: list[dict] = []
        frames: list[dict] = []
        first_detect: dict[str, dict] = {}
        t = 0.0
        status = "timeout"
        for k in range(max_steps):
            cycle_start = perf_counter()
            # ---------------- sensor + perception
            circles = self.targets.circles(t)
            scan = self.lidar.scan(state, obstacles=circles, rng=self.rng)
            dynamic_pts = self.lidar.dynamic_points(scan)
            self.tracker.update(dynamic_pts, int(self.profile["coast_frames"]))
            tracks = self.tracker.confirmed(use_velocity=bool(self.profile["use_velocity"]))

            # ---------------- occlusion analysis (also feeds the risk metrics)
            ocl = None
            if risk_diagnostics or self.profile["occlusion"] or self.record:
                ocl = self.occlusion.analyse(state[:2], self.risk.v_hidden,
                                             self.risk.horizon, self.risk.reach_steps, dt)
            reach_fields = self.risk.reach_fields(self.occlusion) if risk_diagnostics else []
            shadow_area = float(ocl["shadow"].sum() * self.occlusion.res ** 2) if ocl else 0.0

            # ---------------- reference
            s = self.path.project(state[:2])
            d_dock = float(np.linalg.norm(state[:2] - dock[:2]))
            v_ref = self.dock.reference_speed(d_dock)
            goal = dock
            mode = None
            if supervisor is not None:
                path, goal, v_ref, mode = supervisor.reference(t, state, last_u, tracks, v_ref)
                if path is not self.path:
                    self.mpc.reset()
                    self.path = path
                    s = path.project(state[:2])
            ref_xy, ref_th = self.path.sample(s, v_ref, self.mpc.N, dt, goal)
            pred_xy = self._predicted_xy(state, ref_xy)

            # ---------------- obstacle prediction + risk centres
            obs_steps = self._obstacle_steps(tracks, self.mpc.N, dt)
            radii = np.array([tr.radius for tr in tracks]) if tracks else np.zeros(0)
            centres = None
            v_cap = None
            envelope = None
            if self.profile["occlusion"]:
                blocked = bool(tracks) and min(
                    float(np.linalg.norm(state[:2] - tr.pos)) for tr in tracks) < self.risk.block_radius
                # anti-starvation: a target patrolling the corridor must not pin the
                # robot forever; after block_timeout the (observed) target constraints
                # are the only safeguard, so the robot crosses anyway.
                if blocked:
                    if self._blocked_since is None:
                        self._blocked_since = t
                    elif t - self._blocked_since > self.risk.block_timeout:
                        blocked = False
                else:
                    self._blocked_since = None
                envelope = self.risk.speed_envelope(self.occlusion, pred_xy, last_u[0],
                                                    dt, self.mpc.N, now=t, blocked=blocked)
                v_cap = envelope["cap"]
                centres = envelope["centres"][None, :, :]
            risk_overlap = self.risk.path_risk_overlap(self.occlusion, pred_xy,
                                                       reach_fields)

            # ---------------- control
            res = self.mpc.solve(state, ref_xy, ref_th, last_u, self.world.rect_params,
                                 obs_steps, radii, centres, v_cap)
            if res["u"] is None:
                fail_streak += 1
                u = np.array([max(0.0, last_u[0] - robot.a_brake * dt), 0.0])
                status = "mpc_failure"
            else:
                fail_streak = 0
                u = np.asarray(res["u"], dtype=float)

            held, u = self.dock.settle(state, u, dock)
            recovery_action, recovery_margin = None, None
            if command_filter is not None:
                u, recovery_action, recovery_margin = command_filter.apply(
                    state, last_u, u, tracks, scan, mode, res.get("U"))
            cycle_ms = float((perf_counter() - cycle_start) * 1000)
            check = self.dock.check(state, u, dock)

            # ---------------- logging
            clear_t = 1e3
            for c in circles:
                clear_t = min(clear_t, float(np.linalg.norm(state[:2] - np.array([c.x, c.y]))) - c.radius
                              - robot.radius)
            clear_static = float(self.world.rect_clearance(state[:2]) - robot.radius)
            min_clear_target = min(min_clear_target, clear_t)
            min_clear_static = min(min_clear_static, clear_static)
            log.append({
                "t": float(t), "x": float(state[0]), "y": float(state[1]),
                "th": float(state[2]), "v": float(u[0]), "w": float(u[1]),
                "s": float(s), "d_dock": d_dock, "n_tracks": int(len(tracks)),
                "n_detections": int(len(self.tracker.last_detections)),
                "clear_target": float(clear_t), "clear_static": float(clear_static),
                "risk_overlap": float(risk_overlap), "shadow_area": shadow_area,
                "v_cap": float(v_cap[0]) if v_cap is not None else float(robot.v_max),
                "s_enter": (None if envelope is None or envelope["s_enter"] is None
                            else float(envelope["s_enter"])),
                "pos_err": float(check["pos_err"]), "head_err": float(check["head_err"]),
                "status": res["status"], "solve_ms": float(res["seconds"] * 1000.0),
                "cycle_ms": cycle_ms, "mode": mode, "applied_v": float(last_u[0]),
                "recovery_action": recovery_action, "recovery_margin_m": recovery_margin,
                "slack_dyn": float(res["slacks"].get("dynamic_max", np.nan)),
                "slack_risk": float(res["slacks"].get("risk_max", np.nan)),
                "held": bool(held),
            })
            if self.record:
                frames.append({
                    "t": float(t), "pose": state.copy(), "u": u.copy(),
                    "circles": np.array([[c.x, c.y, c.radius] for c in circles]).reshape(-1, 3),
                    "tracks": np.array([[tr.pos[0], tr.pos[1], tr.vel[0], tr.vel[1]]
                                        for tr in tracks]).reshape(-1, 4),
                    "plan": None if res["X"] is None else res["X"][:2, :].copy(),
                    "shadow": (ocl["shadow"].copy() if k % 4 == 0 else None),
                    "frontier": (ocl["frontier"].copy() if k % 4 == 0 else None),
                    "reach": (ocl["reach_masks"][-1].copy()
                              if (k % 4 == 0 and ocl["reach_masks"]) else None),
                    "v_cap": float(v_cap[0]) if v_cap is not None else float(robot.v_max),
                })

            # ---------------- first detection per target
            for truth in self.targets.truth(t):
                name = truth["name"]
                if name in first_detect:
                    continue
                for tr in tracks:
                    if np.linalg.norm(tr.pos - truth["pos"]) < 0.45:
                        first_detect[name] = {
                            "t": float(t),
                            "range": float(np.linalg.norm(state[:2] - truth["pos"])),
                        }
                        break

            # ---------------- collision checks (truth)
            for c in circles:
                if float(np.linalg.norm(state[:2] - np.array([c.x, c.y]))) < c.radius + robot.radius:
                    collisions.append({"t": float(t), "type": "target"})
            if not self.world.is_static_free(state[:2], robot.radius * 0.85):
                collisions.append({"t": float(t), "type": "static"})
            if collisions:
                status = "collision"
                collision_speed = float(abs(last_u[0]))
                break

            # ---------------- termination
            if check["docked"]:
                status = "docked"
                break
            if fail_streak >= 5:
                status = "mpc_failure"
                break

            # ---------------- step
            last_u = u.copy()
            state = robot.step(state, u)
            t += dt

        result = {
            "scenario": self.scenario.name, "method": self.method_key,
            "method_name": self.profile["name"], "seed": self.seed,
            "status": status,
            "success": bool(status == "docked"),
            "time": float(t), "t_steps": int(len(log)),
            "path_length": float(sum(np.linalg.norm(
                np.array([b["x"], b["y"]]) - np.array([a["x"], a["y"]]))
                for a, b in zip(log[:-1], log[1:]))),
            "final": log[-1] if log else None,
            "final_pos_err": float(log[-1]["pos_err"]) if log else 1e3,
            "final_head_err_deg": float(np.rad2deg(log[-1]["head_err"])) if log else 180.0,
            "collisions": collisions,
            "collision_speed": collision_speed,
            "min_clear_target": float(min_clear_target),
            "min_clear_static": float(min_clear_static),
            "solve_ms_mean": float(self.mpc.mean_solve_ms),
            "solve_ms_p95": float(self.mpc.p95_solve_ms),
            "solve_ms_max": float(max(self.mpc.solve_times) * 1000.0) if self.mpc.solve_times else 0.0,
            "mpc_failures": int(self.mpc.n_failures),
            "risk_overlap_mean": float(np.mean([r["risk_overlap"] for r in log])) if log else 0.0,
            "risk_overlap_max": float(np.max([r["risk_overlap"] for r in log])) if log else 0.0,
            "shadow_area_mean": float(np.mean([r["shadow_area"] for r in log])) if log else 0.0,
            "n_tracks_mean": float(np.mean([r["n_tracks"] for r in log])) if log else 0.0,
            "first_detect": first_detect,
            "log": log,
            "path_points": self.path.points.tolist(),
        }
        if self.record:
            result["frames"] = frames
        if verbose:
            print(f"[{self.scenario.name}/{self.method_key}] {status} t={t:.1f}s "
                  f"steps={len(log)} pos_err={result['final_pos_err']*100:.1f}cm "
                  f"mean={result['solve_ms_mean']:.1f}ms")
        return result


