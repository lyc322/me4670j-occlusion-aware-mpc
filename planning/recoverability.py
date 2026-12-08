"""Finite-horizon brake/retreat check for a mapped corridor junction."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from simulation.robot import wrap_angle


class JunctionRecoveryFilter:
    """Check the MPC command against a mapped pedestrian approach.

    An unseen pedestrian can approach through the annotated branch and turn
    either way on the main lane. Fresh first returns exclude individual sampled
    centers; the controller never receives a true pedestrian pose. Clearance
    is a bound within this corridor model and the checked time horizon.
    """

    def __init__(self, robot, world, entry, lane, bay, branch_start: float = 2.70,
                 pedestrian_speed: float = 1.20, use_history: bool = False):
        self.robot = robot
        self.world = world
        self.entry = float(entry)
        self.lane = float(lane)
        self.bay = np.asarray(bay, dtype=float)[:2]
        self.pedestrian_speed = float(pedestrian_speed)
        self.branch_start = float(branch_start)
        self.delay_steps = int(np.ceil(robot.tau_delay / robot.dt - 1e-9))
        # A center between sample points may be farther down the approach.
        count = int(np.ceil((lane - branch_start) / 0.04))
        self.branch_y = np.linspace(branch_start, lane, count + 1)
        self.center_error = float((lane - branch_start) / (2 * count))
        self.branch_band = 0.07
        self.use_history = use_history
        self.possible_centers = None
        self.front_steps = int(np.ceil(pedestrian_speed * robot.dt / (2 * self.center_error)))
        self.boxes = np.asarray([[r.xmin, r.ymin, r.xmax, r.ymax] for r in world.rects],
                                dtype=float).reshape(-1, 4)

    def hidden_front(self, state, scan):
        """Furthest unresolved pedestrian center along the incoming branch."""
        observed_free = np.zeros(len(self.branch_y), dtype=bool)
        if scan is not None:
            ray = np.column_stack((np.cos(scan["angles"]), np.sin(scan["angles"])))
            centers = np.column_stack((np.full(len(self.branch_y), self.entry), self.branch_y))
            offset = centers - state[:2]
            proj = offset @ ray.T
            perpendicular2 = np.maximum(0.0, np.sum(offset**2, axis=1)[:, None] - proj**2)
            # A ray must intersect every modeled disc in the cell's band.
            radius = self.world.target_radius - self.center_error - self.branch_band
            if radius > 0:
                hit = proj - np.sqrt(np.maximum(radius**2 - perpendicular2, 0.0))
                observed_free = np.any((proj > 0) & (perpendicular2 <= radius**2)
                                       & (hit < scan["ranges"][None, :] - 0.04), axis=1)
        mask = ~observed_free
        if self.use_history:
            if self.possible_centers is not None:
                prior = maximum_filter1d(self.possible_centers, size=2 * self.front_steps + 1,
                                         mode="constant")
                # The branch can be entered from its far end or back from the lane.
                prior[:self.front_steps] = True
                prior[-self.front_steps:] = True
                mask &= prior
            self.possible_centers = mask
        possible = self.branch_y[mask]
        if not possible.size:
            return None
        return min(self.lane, float(possible[-1] + self.center_error))

    def bounded(self, previous, v, w):
        dv = self.robot.a_brake * self.robot.dt
        dw = 4 * self.robot.w_max * self.robot.dt
        return self.robot.clip_control([
            np.clip(v, previous[0] - dv, previous[0] + dv),
            np.clip(w, previous[1] - dw, previous[1] + dw),
        ])

    def rollout(self, state, previous, command, *, retreat_direction=0, delay=0, hold=0.4):
        """Roll out the requested prefix, then stop or reverse into the bay."""
        states = [np.asarray(state, dtype=float)]
        controls = []
        control = np.asarray(previous, dtype=float)
        for _ in range(delay):
            control = self.bounded(control, *command)
            controls.append(control)
            states.append(self.robot.step(states[-1], control))
        retreat = retreat_direction != 0
        hold_steps = int(np.ceil(hold / self.robot.dt - 1e-9))
        limit = int(np.ceil(((7.0 if retreat else 2.0) + hold) / self.robot.dt))
        settled_steps = 0
        at_bay = False
        for _ in range(limit):
            v, w = 0.0, 0.0
            if retreat:
                dx, dy = self.bay - states[-1][:2]
                distance = np.hypot(dx, dy)
                at_bay = distance <= 0.12
                if not at_bay:
                    reverse_angle = np.pi if retreat_direction < 0 else 0.0
                    err = float(wrap_angle(np.arctan2(dy, dx) + reverse_angle - states[-1][2]))
                    w = 2.5 * err
                    speed_limit = abs(self.robot.v_min) if retreat_direction < 0 else self.robot.v_max
                    v = retreat_direction * min(speed_limit, max(0.08, distance)) * max(0.0, np.cos(err))
            control = self.bounded(control, v, w)
            controls.append(control)
            states.append(self.robot.step(states[-1], control))
            if np.max(np.abs(control)) < 1e-8 and (not retreat or at_bay):
                settled_steps += 1
                if settled_steps >= hold_steps:
                    return np.asarray(states), controls[0], True
            else:
                settled_steps = 0
        return np.asarray(states), controls[0], False

    def clearance(self, path, tracks, hidden_front):
        # Check the endpoints and middle of every integration step, with a
        # distance allowance for motion between the checked positions.
        xy = np.empty((2 * len(path) - 1, 2))
        xy[::2] = path[:, :2]
        xy[1::2] = (path[:-1, :2] + path[1:, :2]) / 2
        times = np.arange(len(xy)) * self.robot.dt / 2
        pad = self.robot.v_max * self.robot.dt / 4
        edge = np.minimum(xy, np.array([self.world.width, self.world.height]) - xy).min()
        wall = edge
        if len(self.boxes):
            delta = np.maximum(np.maximum(self.boxes[None, :, :2] - xy[:, None, :],
                                          xy[:, None, :] - self.boxes[None, :, 2:]), 0)
            wall = min(wall, float(np.linalg.norm(delta, axis=2).min()))
        gap = wall - self.robot.radius - pad
        for track in tracks:
            predicted = track.pos + times[:, None] * track.vel
            uncertainty = min(0.20, max(0.045, track.sigma)) + 0.12 * times
            residual = (np.linalg.norm(xy - predicted, axis=1) - self.robot.radius
                        - track.radius - uncertainty - pad - np.linalg.norm(track.vel) * self.robot.dt / 4)
            gap = min(gap, float(residual.min()))
        if hidden_front is not None:
            advance = hidden_front + self.pedestrian_speed * times
            vertical_y = np.clip(xy[:, 1], self.branch_start, np.minimum(advance, self.lane))
            vertical = np.hypot(xy[:, 0] - self.entry, xy[:, 1] - vertical_y)
            lateral = np.maximum(advance - self.lane, 0.0)
            along_lane = np.hypot(np.maximum(np.abs(xy[:, 0] - self.entry) - lateral, 0.0),
                                  xy[:, 1] - self.lane)
            along_lane[advance < self.lane] = np.inf
            radius = (self.robot.radius + self.world.target_radius + self.branch_band
                      + pad + self.pedestrian_speed * self.robot.dt / 4)
            gap = min(gap, float(np.minimum(vertical, along_lane).min() - radius))
        return float(gap)

    def mpc_rollout(self, state, previous, controls):
        path = [state]
        control = previous
        for v, w in controls:
            control = self.bounded(control, v, w)
            path.append(self.robot.step(path[-1], control))
        return np.asarray(path), control

    def apply(self, state, previous, requested, tracks, scan, mode, plan_controls=None):
        # This junction model covers the approach, side bay and junction exit.
        if (mode not in ("approach", "pass", "retreat") or abs(state[0] - self.entry) > 5.0
                or abs(state[1] - self.lane) > 1.6):
            self.possible_centers = None
            return requested, "outside", None
        hidden = self.hidden_front(state, scan)
        near_bay = abs(state[0] - self.bay[0]) < 2.0
        retreat_plan = None
        if mode == "retreat" and near_bay and plan_controls is not None:
            # During an active yield, also consider the MPC's curved maneuver.
            # A straight brake may leave the robot in the pedestrian's path.
            retreat_plan, _ = self.mpc_rollout(state, previous, plan_controls.T)
            steps = self.delay_steps + 5
            lead, end_control = self.mpc_rollout(state, previous, plan_controls.T[:steps])
            for direction in (1, -1):
                tail, _, arrived = self.rollout(lead[-1], end_control, end_control,
                                                retreat_direction=direction)
                if arrived:
                    gap = self.clearance(np.concatenate((lead[:-1], tail)), tracks, hidden)
                    if gap >= 0:
                        return requested, "pass_with_retreat", gap
        # A stopped robot can still obstruct an oncoming pedestrian. Keep
        # checking the lane footprint during a short terminal waiting period.
        stop_hold = 1.0
        for fraction in (1.0, 0.5, 0.0) if requested[0] > 0.025 else (1.0,):
            candidate = self.bounded(previous, requested[0] * fraction, requested[1])
            path, _, stopped = self.rollout(state, previous, candidate, delay=self.delay_steps + 1,
                                            hold=stop_hold)
            gap = self.clearance(path, tracks, hidden)
            if stopped and gap >= 0:
                return candidate, "pass" if fraction == 1.0 else "limit", gap
            if near_bay:
                for direction in (1, -1):
                    path, _, arrived = self.rollout(state, previous, candidate,
                                                     retreat_direction=direction,
                                                     delay=self.delay_steps + 1)
                    if arrived:
                        gap = self.clearance(path, tracks, hidden)
                        if gap >= 0:
                            return candidate, "pass_with_retreat" if fraction == 1.0 else "limit", gap
        path, braking, stopped = self.rollout(state, previous, requested, hold=stop_hold)
        gap = self.clearance(path, tracks, hidden)
        if near_bay:
            for direction in (1, -1):
                path, escape, arrived = self.rollout(state, previous, requested, retreat_direction=direction)
                if arrived:
                    retreat_gap = self.clearance(path, tracks, hidden)
                    if retreat_gap >= 0:
                        return escape, "retreat", retreat_gap
        if retreat_plan is not None:
            # If neither backup is verified, compare lane-blocking braking
            # with the proposed egress over the same finite prediction horizon.
            n = len(retreat_plan)
            wait = np.repeat(path[-1:], max(n - len(path), 0), axis=0)
            stop_prefix = np.concatenate((path, wait))[:n]
            stop_gap = self.clearance(stop_prefix, tracks, hidden)
            egress_gap = self.clearance(retreat_plan, tracks, hidden)
            if (egress_gap > stop_gap + 0.03
                    and self.clearance(retreat_plan, [], None) >= 0):
                return requested, "unverified_egress", egress_gap
        if stopped and gap >= 0:
            return braking, "brake", gap
        return braking, "unverified_brake", gap
