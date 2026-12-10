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

import hashlib
import json
import time

import numpy as np
from time import perf_counter

from configs import configs
from perception.occlusion import OcclusionAnalysis
from perception.tracker import Tracker
from planning.docking import DockController
from planning.global_planner import GlobalPlanner
from planning.mpc import MPC
from planning.risk_model import RiskModel, aperture_width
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
        risk_cfg = dict(self.cfg["risk"])
        if self.profile.get("min_vcap") is not None:
            # D1 allows a true stop; C keeps the 0.05 m/s floor
            risk_cfg["min_vcap"] = float(self.profile["min_vcap"])
        self.risk = RiskModel(risk_cfg, robot_cfg)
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

    def _yield_offset(self, state, tracks, ref_xy) -> tuple[float, np.ndarray | None]:
        """D1 behaviour: when an observed target is close and ahead, step aside.

        Returns ``(amplitude, normal)`` (0 and None when no sideways move is safe).
        The side is chosen *away* from the target and the amplitude is the largest of
        0.8 / 0.5 / 0.3 m for which every shifted reference point is statically free -
        so the robot never yields into a wall.  Without a target this returns 0 and the
        reference is untouched (A/B/C are unaffected).
        """
        if not tracks:
            return 0.0, None
        s_now = float(self.path.project(state[:2]))
        tangent = self.path.state_at(min(s_now + 0.8, self.path.length))[0] - state[:2]
        norm = float(np.linalg.norm(tangent))
        if norm < 1e-6:
            return 0.0, None
        tangent = tangent / norm
        normal = np.array([-tangent[1], tangent[0]])
        # is there a target close enough to matter?  Any direction: in a corridor the
        # target's lane and the robot's lane may coincide, so a target that is about to
        # come back along the corridor still matters while it is 3 m away.
        threatened = any(float(np.linalg.norm(state[:2] - tr.pos)) <= 3.0 for tr in tracks)
        if not threatened:
            return 0.0, None

        # choose the side with the most static room, not the target's bearing: for a
        # target coming up from behind the bearing is almost along the path and would
        # pick the side arbitrarily.  Yielding towards the free side is what keeps the
        # robot out of the corridor the target is using.
        best_amp, best_side, best_room = 0.0, None, -1e9
        for side in (1.0, -1.0):
            room = 1e9
            for k in range(2, ref_xy.shape[1]):
                point = ref_xy[:, k] + side * normal * 1.2
                room = min(room, float(self.world.rect_clearance(point)
                                       - self.world.robot_radius))
            if room < 0.02:
                continue
            for amp in (1.2, 0.9, 0.6, 0.3):
                ok = True
                for k in range(2, ref_xy.shape[1]):
                    point = ref_xy[:, k] + side * normal * amp
                    if not self.world.is_static_free(point, self.robot.radius + 0.05):
                        ok = False
                        break
                if ok:
                    if room > best_room:
                        best_room, best_amp, best_side = room, amp, side
                    break
        if best_side is None:
            return 0.0, None
        return best_amp, best_side * normal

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
            command_filter=None, branch_planner=None) -> dict:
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
        self._peek_elapsed = 0.0
        config_hash = hashlib.sha1(
            json.dumps(self.cfg, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:12]
        collisions = []
        collision_speed = None
        collision_rel_speed = None
        log: list[dict] = []
        frames: list[dict] = []
        first_detect: dict[str, dict] = {}
        t = 0.0
        status = "timeout"
        for k in range(max_steps):
            cycle_start = time.perf_counter()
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
                # recovery-behaviour hook (branch occlusion-recovery): may switch the
                # reference path/goal and store the behaviour mode
                path, goal, v_ref, mode = supervisor.reference(t, state, last_u, tracks, v_ref)
                if path is not self.path:
                    self.mpc.reset()
                    self.path = path
                    s = path.project(state[:2])
            ref_xy, ref_th = self.path.sample(s, v_ref, self.mpc.N, dt, goal)
            if self.profile.get("yield_offset"):
                yield_amp, yield_dir = self._yield_offset(state, tracks, ref_xy)
                if yield_amp > 0.0 and yield_dir is not None:
                    # taper the shift so the near-horizon reference stays feasible;
                    # the MPC's own static constraints still bound the motion
                    ramp = np.clip(np.arange(ref_xy.shape[1]) / 6.0, 0.0, 1.0)
                    ref_xy = ref_xy + yield_dir[:, None] * (yield_amp * ramp)[None, :]
            pred_xy = self._predicted_xy(state, ref_xy)

            # ---------------- obstacle prediction + risk centres
            obs_steps = self._obstacle_steps(tracks, self.mpc.N, dt)
            radii = np.array([tr.radius for tr in tracks]) if tracks else np.zeros(0)
            centres = None
            v_cap = None
            envelope = None
            if self.profile["occlusion"]:
                directional = bool(self.profile.get("directional_block", False))
                escape_enabled = bool(self.profile.get("escape_commit", False))
                robot_vel = last_u[0] * np.array([np.cos(state[2]), np.sin(state[2])])
                blocked = False
                escape = False
                for tr in tracks:
                    dist = float(np.linalg.norm(state[:2] - tr.pos))
                    if dist < self.risk.block_radius:
                        if not directional:
                            blocked = True
                        elif float(self.path.project(tr.pos)) > s - 0.2:
                            # D1: only something *ahead* on my own route blocks the
                            # commit; a target behind must not disable it
                            blocked = True
                    if escape_enabled and dist < self.risk.block_radius + 0.6:
                        if float(self.path.project(tr.pos)) < s - 0.3:
                            los = (state[:2] - tr.pos) / max(dist, 1e-6)
                            closing = float(np.dot(np.asarray(tr.vel, float) - robot_vel,
                                                   los))
                            if closing > 0.2:
                                escape = True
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
                # ---------------- D2 / hybrid: reachability risk + pre-observation
                hold_override = None
                peek_time = 0.0
                narrow = False
                if self.profile.get("peek") or self.profile.get("hybrid"):
                    state_dict = self.occlusion.state
                    if state_dict is not None and "d_shadow" in state_dict:
                        threshold = self.risk.reference_clearance() + self.risk.gap
                        s_edge = None
                        for ds in np.arange(0.0, 2.0, 0.1):
                            point = self.path.state_at(min(s + ds, self.path.length))[0]
                            if float(self.occlusion.sample_field(
                                    state_dict["d_shadow"], point)[0]) < threshold:
                                s_edge = float(s) + float(ds)
                                break
                        if s_edge is not None and s_edge - s <= 1.5:
                            entry = self.path.state_at(min(s_edge + 0.05, self.path.length))[0]
                            before = self.path.state_at(max(s_edge - 0.05, 0.0))[0]
                            width = aperture_width(self.world, entry, entry - before,
                                                   half_span=2.5, step=0.05,
                                                   radius=robot.radius + 0.02)
                            narrow = width < self.risk.narrow_aperture
                if narrow:
                    # a doorway/aisle is too narrow to stop inside and see anything:
                    # hold further back and look before entering
                    hold_override = self.risk.narrow_hold_margin
                    peek_time = self.risk.peek_time
                # the peek timer counts time the robot was really standing still
                if narrow:
                    if abs(float(last_u[0])) <= 0.05:
                        self._peek_elapsed = min(self._peek_elapsed + dt, 5.0)
                    else:
                        self._peek_elapsed = 0.0
                else:
                    self._peek_elapsed = 0.0
                if self.profile.get("hybrid"):
                    # F: reachability risk everywhere (it is what makes the tight
                    # geometries work) plus C's stand-off while the robot is still blind.
                    # The stand-off exists to buy an observation before entering; once a
                    # target is observed close by, holding back would only put the robot
                    # in its path (that is exactly how C fails).
                    risk_mode = "reach"
                    if narrow:
                        hold_override = self.risk.narrow_hold_margin
                    else:
                        near_track = bool(tracks) and min(
                            float(np.linalg.norm(state[:2] - tr.pos))
                            for tr in tracks) < self.risk.release_radius
                        hold_override = 0.0 if near_track else self.risk.hold_margin
                else:
                    risk_mode = "reach" if self.profile.get("reach_risk") else "shadow"
                    if risk_mode == "reach":
                        # E: no stand-off in the open, but keep the narrow-opening one
                        hold_override = (self.risk.narrow_hold_margin if narrow else 0.0)
                envelope = self.risk.speed_envelope(self.occlusion, pred_xy, last_u[0],
                                                    dt, self.mpc.N, now=t, blocked=blocked,
                                                    escape=escape, risk_mode=risk_mode,
                                                    hold_margin=hold_override,
                                                    peek_time=peek_time,
                                                    peek_elapsed=self._peek_elapsed)
                v_cap = envelope["cap"]
                centres = envelope["centres"][None, :, :]
            if v_cap is None and self.profile.get("v_cap") is not None:
                # B-slow baseline: the same predictive controller with a hard speed cap
                v_cap = np.full(self.mpc.N, float(self.profile["v_cap"]))
            branch_decision = None
            if branch_planner is not None and d_dock > 0.55:
                # visibility-aware branch MPC (planning/branch_d2.py): it may shorten the
                # horizon reference and tighten the speed cap further
                if branch_planner.predictor is not None:
                    branch_planner.predictor.update(t, tracks)
                    if tracks:
                        obs_steps = branch_planner.pedestrians(
                            tracks, np.arange(self.mpc.N) * dt).transpose(0, 2, 1)
                branch_decision = branch_planner.plan(k, state, last_u, scan, tracks, v_ref)
                v_ref = min(v_ref, branch_decision["speed"])
                ref_xy, ref_th = self.path.sample(s, v_ref, self.mpc.N, dt, goal)
                if branch_decision["active"]:
                    limits = np.maximum(
                        v_ref, last_u[0]
                        - robot.a_brake * dt * np.arange(1, self.mpc.N + 1))
                    v_cap = limits if v_cap is None else np.minimum(v_cap, limits)
            risk_overlap = self.risk.path_risk_overlap(self.occlusion, pred_xy,
                                                       reach_fields)

            # ---------------- control
            res = self.mpc.solve(state, ref_xy, ref_th, last_u, self.world.rect_params,
                                 obs_steps, radii, centres, v_cap)
            if res["u"] is None:
                fail_streak += 1
                # the warm start can be the reason a solve fails (it may be infeasible
                # for the new obstacle set); drop it and let the next cycle start cold
                self.mpc.reset()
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
            cycle_ms = float((time.perf_counter() - cycle_start) * 1000.0)
            check = self.dock.check(state, u, dock)
            loop_ms = cycle_ms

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
                "branch_decision": branch_decision,
                "slack_dyn": float(res["slacks"].get("dynamic_max", np.nan)),
                "slack_risk": float(res["slacks"].get("risk_max", np.nan)),
                "loop_ms": float(loop_ms),
                "held": bool(held), "peek": bool(envelope is not None
                                       and envelope.get("peek_left", 0.0) > 0.0),
                "narrow": bool(narrow) if self.profile.get("occlusion") else False,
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
                # how fast was the robot when the contact happened? A crash at low
                # speed means the (non-cooperative) target walked into a robot that
                # had already stopped; a crash at speed is a planning/dodging error.
                collision_speed = float(abs(log[-1]["v"]) if log else 0.0)
                # relative contact speed (robot velocity vector vs the struck target)
                if circles and log:
                    robot_v = log[-1]["v"] * np.array([np.cos(log[-1]["th"]),
                                                       np.sin(log[-1]["th"])])
                    struck = min(circles, key=lambda c: float(np.linalg.norm(
                        state[:2] - np.array([c.x, c.y]))))
                    for truth in self.targets.truth(t):
                        if float(np.linalg.norm(np.asarray(truth["pos"])
                                                - np.array([struck.x, struck.y]))) < 0.35:
                            collision_rel_speed = float(np.linalg.norm(
                                robot_v - np.asarray(truth["vel"], float)))
                            break
                break

            # ---------------- termination
            if check["docked"]:
                status = "docked"
                break
            if fail_streak >= 10:
                # 10 consecutive failed solves (1 s of braking, with a cold restart in
                # between) is a real fault, not a transient; one cold retry after a
                # single failure is counted in ``mpc_failures`` but does not abort.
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
            "collision_rel_speed": collision_rel_speed,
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
            # --- diagnostics for the randomised / paired experiment protocol
            "near_miss_ratio": float(np.mean([r["clear_target"] < 0.20 for r in log]))
            if log and min_clear_target < 1e2 else 0.0,
            "loop_ms_mean": float(np.mean([r["loop_ms"] for r in log])) if log else 0.0,
            "loop_ms_p95": float(np.percentile([r["loop_ms"] for r in log], 95)) if log else 0.0,
            "loop_ms_p99": float(np.percentile([r["loop_ms"] for r in log], 99)) if log else 0.0,
            "loop_ms_max": float(np.max([r["loop_ms"] for r in log])) if log else 0.0,
            "deadline_miss_ratio": float(np.mean([r["loop_ms"] > 100.0 for r in log]))
            if log else 0.0,
            "slack_dyn_max": float(np.nanmax([r["slack_dyn"] for r in log]))
            if log and np.any(np.isfinite([r["slack_dyn"] for r in log])) else 0.0,
            "slack_dyn_steps": int(sum(1 for r in log if r["slack_dyn"] > 1e-3)),
            "config_hash": config_hash,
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


