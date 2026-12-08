"""Paired first-round closed-loop benchmark for lab corridors."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments.scenarios import Scenario, target
from planning.global_planner import PathReference, resample
from planning.recoverability import JunctionRecoveryFilter
from simulation.simulator import ClosedLoopSimulator


METHODS = ("short", "bypass", "C", "retreat", "fixed", "adaptive", "fixed_probe")
TRAFFIC = ("clear", "crossing", "oncoming", "blocked")
START = (2.05, 6.6, 0.0)
DOCK = (22.25, 6.6, 0.0)
LANE = 4.185


def experiment(layout, traffic, seed, blockage_seconds=None, bypass_y=None, *,
               pedestrian_speed=None, pedestrian_delay=None):
    shift = 0.6 if layout in ("offset", "baffle") else 0.0
    near = 9.75 + shift
    entry = 12.31 + shift
    south = 11.25 if layout in ("offset", "baffle") else 12.25
    if bypass_y is not None:
        south = bypass_y
    walls = [
        [5.4, 0, 11.65 + shift, 2.65],
        [near, 2.65, 11.65 + shift, 3.71],
        [13 + shift, 0, 17.6, 2.65],
        [13 + shift, 2.65, 14.85 + shift, 3.71],
        [5.4, 4.66, 17.6, 9.45],
        [5.4, 13.1, 10.1, 14],
        [12.45, 13.1, 17.6, 14],
    ]
    if layout == "baffle":
        # An internal wall return occludes the middle of the side doorway.
        walls.append([entry - 0.63, 2.62, entry - 0.40, 3.28])
    rng = np.random.default_rng(seed)
    targets = []
    if traffic == "blocked":
        targets = [target([(near + 1.25, LANE), (near + 1.275, LANE)], 0.2, mode="stop")]
        if blockage_seconds is not None:
            start_x = near + 1.25
            # At the center of the choke from t=0. An intermediate waypoint
            # gives an explicit dwell before the obstacle leaves along the lane.
            targets = [target([(start_x, LANE), (start_x + 0.01, LANE),
                               (entry + 5.8, LANE), (entry + 5.8, 5.5)],
                              0.8, mode="stop", pause=max(0.1, blockage_seconds))]
    elif traffic == "crossing":
        targets = [target([(entry, 2.7), (entry, LANE), (entry + 5.8, LANE),
                           (entry + 5.8, 5.3)], rng.uniform(0.60, 0.95), mode="stop",
                          delay=rng.uniform(12.0, 22.0), accel=0.9)]
    elif traffic == "oncoming":
        targets = [target([(entry, 2.7), (entry, LANE), (2.8, LANE)], rng.uniform(0.60, 0.80),
                          mode="stop", delay=rng.uniform(12.0, 15.0), accel=0.9)]
    if targets:
        if pedestrian_speed is not None:
            targets[0]["speed"] = float(pedestrian_speed)
        if pedestrian_delay is not None:
            targets[0]["delay"] = float(pedestrian_delay)
    scenario = Scenario(
        f"{layout}_{traffic}", "Lab corridors", start=START, dock=DOCK,
        walls=walls, furniture=[], targets=targets, width=24, height=14,
    )
    assert not scenario.validate(), scenario.validate()
    return scenario, near, entry, south


def route(points, goal):
    points = np.asarray(points, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]
    return PathReference(resample(points[keep]), dock=goal)


class CorridorSupervisor:
    def __init__(self, world, near, entry, south, method, *, slow_approach=False):
        self.method = method
        self.world = world
        self.near = near
        self.entry = entry
        self.south = south
        self.slow_approach = slow_approach
        self.bay = np.array([near - 0.90, 3.20, np.pi / 2])
        candidates = np.array([near - 1.2, near - 0.8, near - 0.30])
        samples = [(entry, y) for y in np.linspace(2.8, LANE, 13)]
        self.probe_x = max(candidates, key=lambda x: sum(
            np.linalg.norm(np.array(p) - [x, LANE]) <= 3.0
            and world.segment_clear((x, LANE), p)
            for p in samples
        ))
        if method == "fixed_probe":
            self.probe_x = near - 1.2
        self.probe = np.array([self.probe_x, LANE, 0.0])
        self.short = route([START[:2], (4, 6.6), (4, LANE), (18.85, LANE),
                            (18.85, 6.6), DOCK[:2]], DOCK)
        self.alternate = route([START[:2], (4, south), (18.85, south),
                                (18.85, 6.6), DOCK[:2]], DOCK)
        self.mode = "approach"
        self.goal = self.probe
        self.path = route([START[:2], (4, 6.6), (4, LANE), self.probe[:2]], self.goal)
        self.observed_since = None
        self.clear_since = None
        self.wait_since = None
        self.last_blocked_at = None
        self.blocker_hold = 0.0
        self.stationary_since = None

    def occupied(self, tracks):
        for track in tracks:
            xy = track.pos + np.arange(0, 2.01, 0.1)[:, None] * track.vel
            margin = self.world.robot_radius + track.radius + min(track.sigma, 0.15)
            if np.any((xy[:, 0] >= self.near - margin)
                      & (xy[:, 0] <= self.entry + 1.0 + margin)
                      & (np.abs(xy[:, 1] - LANE) <= margin)):
                return True
        return False

    def change(self, mode, state, waypoints, goal):
        points = [state[:2], *waypoints, goal[:2]]
        if not all(self.world.segment_clear(a, b, 0.23) for a, b in zip(points, points[1:])):
            return False
        self.path = route(points, goal)
        self.goal = goal
        self.mode = mode
        return True

    def reference(self, now, state, prev_u, tracks, cruise):
        if (self.slow_approach and self.mode == "approach"
                and self.near - 2.3 <= state[0] <= self.near
                and abs(state[1] - LANE) < 0.3):
            cruise = min(cruise, 0.25)
        blocked = self.occupied(tracks)
        if blocked:
            fresh_block = self.last_blocked_at is None or now - self.last_blocked_at > self.blocker_hold
            self.last_blocked_at = now
            observed = [track for track in tracks if track.misses == 0]
            stationary = any(
                self.near - 0.5 <= track.pos[0] <= self.entry + 1.5
                and abs(track.pos[1] - LANE) < 0.65 and np.linalg.norm(track.vel) < 0.22
                for track in observed
            )
            if stationary:
                if self.stationary_since is None:
                    self.stationary_since = now
                if now - self.stationary_since >= 1.0:
                    self.blocker_hold = 24.0
            elif observed or fresh_block:
                self.blocker_hold = 2.0
                self.stationary_since = None
        arrived = np.linalg.norm(state[:2] - self.goal[:2]) <= 0.16 and abs(prev_u[0]) <= 0.12
        # Recheck until the robot actually enters the narrow section.
        if self.mode == "pass" and state[0] <= self.near - self.world.robot_radius:
            if blocked and self.change("retreat", state, [], self.bay):
                self.clear_since = None
        meeting = any(
            track.vel[0] < -0.15 and track.pos[0] > state[0]
            and abs(track.pos[1] - LANE) < 0.5 for track in tracks
        )
        if (self.mode == "approach" and meeting and self.near - 2.5 <= state[0] <= self.near
                and abs(state[1] - LANE) < 0.3):
            if self.change("retreat", state, [], self.bay):
                self.clear_since = None
        elif self.mode == "approach" and arrived:
            self.observed_since = now if self.observed_since is None else self.observed_since
            if blocked:
                if self.change("retreat", state, [], self.bay):
                    self.clear_since = None
            elif now - self.observed_since >= 0.5:
                self.change("pass", state, [(18.85, LANE), (18.85, 6.6)], np.array(DOCK))
        elif self.mode == "retreat" and arrived:
            if self.wait_since is None:
                self.wait_since = now
            approaching_bay = any(
                track.pos[0] >= self.bay[0] - 0.5 and track.pos[0] <= self.entry + 1.0
                and abs(track.pos[1] - LANE) < 0.50 for track in tracks
            )
            # The wall hides the occupied section from the bay. Retain a recent
            # stationary detection so a lost track cannot immediately imply a clear lane.
            remembered = (self.last_blocked_at is not None
                          and now - self.last_blocked_at < self.blocker_hold)
            if blocked or approaching_bay or remembered:
                self.clear_since = None
                bypass = [(4, LANE), (4, self.south), (18.85, self.south), (18.85, 6.6)]
                remaining = np.asarray([state[:2], *bypass, DOCK[:2]])
                # Reserve time for leaving the bay, slowing at turns and settling at the dock.
                bypass_time = float(np.linalg.norm(np.diff(remaining, axis=0), axis=1).sum() / 0.6) + 3.0
                near_time = (np.linalg.norm(state[:2] - self.probe[:2]) + self.short.length
                             - self.short.project(self.probe[:2])) / 0.6
                budget = min(bypass_time - near_time, max(0.0, 90.0 - now - bypass_time))
                if self.method == "fixed":
                    budget = 6.0
                if self.method in ("fixed", "adaptive", "fixed_probe") and now - self.wait_since >= budget:
                    self.change("reroute", state, bypass, np.array(DOCK))
            else:
                self.clear_since = now if self.clear_since is None else self.clear_since
                if now - self.clear_since >= 0.5:
                    self.change("approach", state, [], self.probe)
                    self.observed_since = None
        distance = np.linalg.norm(state[:2] - self.goal[:2])
        speed = min(cruise, max(0.07, 0.9 * distance)) if self.mode in ("approach", "retreat") else cruise
        return self.path, self.goal, speed, self.mode


def run(layout, traffic, method, seed, blockage_seconds=None, bypass_y=None, *, recoverability=False,
        pedestrian_speed=None, pedestrian_delay=None, bay_offset=0.0, recovery_history=False,
        slow_approach=False):
    scenario, near, entry, south = experiment(layout, traffic, seed, blockage_seconds, bypass_y,
                                              pedestrian_speed=pedestrian_speed,
                                              pedestrian_delay=pedestrian_delay)
    sim = ClosedLoopSimulator(scenario, method="C" if method == "C" else "B", seed=seed,
                              overrides={"mpc": {"slots": {"static_rects": len(scenario.walls),
                                                           "obstacles": 3, "risk": 2}}})
    supervisor = CorridorSupervisor(sim.world, near, entry, south, method, slow_approach=slow_approach)
    supervisor.bay[0] += bay_offset
    if not sim.world.is_free(supervisor.bay[:2], 0.23):
        raise ValueError("Retreat bay is too close to a wall")
    sim.path = supervisor.alternate if method == "bypass" else supervisor.short
    for a, b in zip(sim.path.points, sim.path.points[1:]):
        assert sim.world.segment_clear(a, b, 0.23)
    gate = (JunctionRecoveryFilter(sim.robot, sim.world, entry, LANE, supervisor.bay,
                                   use_history=recovery_history) if recoverability else None)
    result = sim.run(supervisor=None if method in ("short", "bypass", "C") else supervisor,
                     risk_diagnostics=False, command_filter=gate)
    log = result["log"]
    approach = next((row["t"] for row in log if row["x"] >= entry - 3.5
                     and abs(row["y"] - LANE) < 0.5), None)
    exit_time = next((row["t"] for row in log if row["x"] >= entry + 0.6), None)
    detection = next((row for row in log if row["n_tracks"] > 0), None)
    modes = [row["mode"] for row in log if row["mode"] is not None]
    cycle_ms = [row["cycle_ms"] for row in log]
    keys = ("status", "time", "success", "final_pos_err", "final_head_err_deg",
            "min_clear_static", "min_clear_target", "collision_speed", "solve_ms_p95")
    summary = {key: result[key] for key in keys}
    summary.update(layout=layout, traffic=traffic, method=method, seed=seed,
                   recoverability=recoverability, bay_offset=bay_offset,
                   pedestrian_speed=pedestrian_speed, pedestrian_delay=pedestrian_delay,
                   recovery_steps=dict(Counter(row["recovery_action"] for row in log
                                               if row["recovery_action"] is not None)),
                   junction_time_s=(exit_time - approach if approach is not None
                                    and exit_time is not None else None),
                   detected_at_s=detection["t"] if detection is not None else None,
                   bay_distance_at_detection_m=(float(np.linalg.norm(
                       np.array([detection["x"], detection["y"]]) - supervisor.bay[:2]))
                       if detection is not None else None),
                   blockage_seconds=blockage_seconds, bypass_y=bypass_y,
                   reference_bypass_m=float(supervisor.alternate.length),
                   probe_x=float(supervisor.probe_x), mode_steps=dict(Counter(modes)),
                   cycle_p95_ms=float(np.percentile(cycle_ms, 95)),
                   cycle_miss_rate=float(np.mean(np.asarray(cycle_ms) > 100)))
    if traffic == "clear":
        summary["min_clear_target"] = None
    return summary, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", nargs="+", choices=("base", "offset"), default=["base", "offset"])
    parser.add_argument("--traffic", nargs="+", choices=TRAFFIC, default=TRAFFIC)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--traces", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for layout in args.layouts:
            for traffic in args.traffic:
                for seed in args.seeds:
                    for method in args.methods:
                        summary, log = run(layout, traffic, method, seed)
                        row = {**summary, "trace": log} if args.traces else summary
                        print(json.dumps(row), file=out, flush=True)
                        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
