"""Sampled two-stage MPC on the reference path, tracked by the existing NMPC."""

import numpy as np
from scipy import ndimage

from perception.occlusion import OcclusionAnalysis


class BranchD2:
    """Plan a common motion prefix with nominal and contingency speed branches."""

    def __init__(self, simulator, variant, capture=False, predictor=None):
        self.robot = simulator.robot
        self.path = simulator.path
        self.grid = OcclusionAnalysis(simulator.world, {"resolution": .16},
                                      self.robot.radius, simulator.world.target_radius)
        self.range = simulator.lidar.max_range
        self.variant = variant
        self.capture = capture
        self.predictor = predictor
        self.period = 3
        self.step = 0.25
        self.horizon = 9
        self.shared = 3
        self.pedestrian_speed = 0.95
        self.radius = self.robot.radius + simulator.world.target_radius
        self.possible = None
        self.last = None

    def _spread(self, mask, seconds):
        n = int(np.ceil(self.pedestrian_speed * seconds / self.grid.res))
        if n <= 0 or not mask.any():
            return mask.copy()
        return ndimage.binary_dilation(mask, iterations=n, mask=self.grid.free) & self.grid.free

    def _visibility(self, state, scan):
        delta = self.grid.points - state[:2]
        dist = np.linalg.norm(delta, axis=2)
        angles = np.asarray(scan["angles"])
        relative = (np.arctan2(delta[..., 1], delta[..., 0]) - angles[0]) % (2*np.pi)
        ray = np.rint(relative * len(angles) / (2*np.pi)).astype(int) % len(angles)
        reachable = self.grid.free & (dist < self.range - .12)
        # A pedestrian centered here would intercept this ray before its center.
        # Allow for the 0.16 m cell extent and the angular sampling.
        clear = reachable & (dist - .11 < np.asarray(scan["ranges"])[ray])
        return reachable, clear

    def _update(self, state, scan):
        local, clear = self._visibility(state, scan)
        if self.possible is None or self.variant == "no_memory":
            self.possible = self.grid.free & ~clear
        else:
            previous = self._spread(self.possible, self.period * self.robot.dt)
            self.possible = (previous | (self.grid.free & ~local)) & ~clear
        return local & self.possible

    def _roll(self, start, speed, requests):
        positions = []
        speeds = []
        dv = self.robot.a_brake * self.step
        for requested in requests:
            speed = float(np.clip(requested, speed - dv, speed + dv))
            start = float(np.clip(start + speed * self.step, 0., self.path.length))
            positions.append(start)
            speeds.append(speed)
        positions = np.asarray(positions)
        xy = np.column_stack([np.interp(positions, self.path.arc, self.path.points[:, i]) for i in (0, 1)])
        return xy, positions, np.asarray(speeds)

    def _gaps(self, masks, xy):
        indices = np.clip((xy / self.grid.res).astype(int), 0, [self.grid.nx-1, self.grid.ny-1])
        return masks[np.arange(len(xy)), indices[:, 0], indices[:, 1]] - self.radius

    def _fields(self, hidden, start_step, end_step):
        fields = []
        for i in range(start_step, end_step):
            reach = self._spread(hidden, (i + 1) * self.step)
            fields.append(ndimage.distance_transform_edt(~reach) * self.grid.res
                          if reach.any() else np.full(reach.shape, 10.))
        return np.asarray(fields)

    def pedestrians(self, tracks, times):
        if self.predictor is not None:
            return self.predictor.forecast(tracks, times)
        return np.asarray([track.pos + times[:, None] * track.vel for track in tracks])

    def plan(self, tick, state, previous, scan, tracks, cruise):
        if self.last is not None and tick % self.period:
            return self.last
        hidden = self._update(state, scan)
        start = self.path.project(state[:2])
        previous_speed = max(0., previous[0])
        probe, _, _ = self._roll(start, previous_speed, [cruise] * self.horizon)
        times = np.arange(1, self.horizon + 1) * self.step
        if tracks and self.variant in ("branch", "no_memory"):
            people = self.pedestrians(tracks, times)
            def gap(path):
                return np.linalg.norm(path[None, :, :] - people, axis=-1).min() - self.radius
            if gap(probe) < .14:
                wait, _, _ = self._roll(start, previous[0], [0.] * self.horizon)
                back, _, _ = self._roll(start, previous[0], [self.robot.v_min] * self.horizon)
                reverse = gap(back) - gap(wait) > .07 and start > .35
                self.last = {"active": True, "speed": self.robot.v_min if reverse else 0.,
                             "mode": "observed_yield", "backup_gap": float(gap(back if reverse else wait))}
                if self.capture:
                    self.last.update(nominal=probe.tolist(), contingency=(back if reverse else wait).tolist(),
                                     shared_steps=0, hidden=self.grid.points[hidden].tolist())
                return self.last
        dx = self.grid.points[..., None, :] - probe[None, None, 3::2, :]
        relevant = np.min(np.linalg.norm(dx, axis=-1), axis=2) < 1.12
        hidden &= relevant
        if not hidden.any():
            self.last = {"active": False, "speed": cruise, "mode": "clear"}
            return self.last
        if self.variant == "fixed":
            self.last = {"active": True, "speed": min(cruise, .25), "mode": "fixed"}
            return self.last

        full = self._fields(hidden, 0, self.horizon)
        best = None
        for speed in sorted({0., min(.2, cruise), min(.4, cruise), cruise}):
            go, s_go, speeds = self._roll(start, previous_speed,
                                          [speed] * self.shared + [cruise] * (self.horizon - self.shared))
            stop, s_stop, _ = self._roll(start, previous_speed,
                                         [speed] * self.shared + [0.] * (self.horizon - self.shared))
            retreat, _, _ = self._roll(start, previous_speed,
                                       [speed] * self.shared + [self.robot.v_min] * (self.horizon - self.shared))
            tracks_gap = np.full(self.horizon, 10.)
            stop_tracks_gap = tracks_gap.copy()
            retreat_tracks_gap = tracks_gap.copy()
            for position in self.pedestrians(tracks, times):
                tracks_gap = np.minimum(tracks_gap, np.linalg.norm(go-position, axis=1) - self.radius)
                stop_tracks_gap = np.minimum(stop_tracks_gap, np.linalg.norm(stop-position, axis=1) - self.radius)
                retreat_tracks_gap = np.minimum(retreat_tracks_gap,
                                                np.linalg.norm(retreat-position, axis=1) - self.radius)
            risk_go = self._gaps(full, go)
            risk_stop = self._gaps(full, stop)
            resolved = 0.
            if self.variant != "single":
                view = go[self.shared - 1]
                distance = np.linalg.norm(self.grid.points - view, axis=-1)
                observable = ~self.grid._blocked(view).reshape(hidden.shape) & (distance < self.range - .25)
                resolved = float(np.count_nonzero(hidden & observable) / np.count_nonzero(hidden))
                if resolved > 0:
                    # A clear future scan eliminates only cells geometrically visible at the split.
                    # The current action and contingency still use the unconditioned reachable sets.
                    unseen_at_split = self._spread(hidden, self.shared * self.step) & ~observable
                    remainder = self._fields(unseen_at_split, 0, self.horizon - self.shared)
                    risk_go[self.shared:] = self._gaps(remainder, go[self.shared:])
            go_cost = np.maximum(0., .09 - np.minimum(risk_go, tracks_gap)) ** 2
            stop_cost = np.maximum(0., .09 - np.minimum(risk_stop, stop_tracks_gap)) ** 2
            backup_gap = np.minimum(risk_stop, stop_tracks_gap)
            backup = stop
            if self.variant != "single":
                retreat_gap = np.minimum(self._gaps(full, retreat), retreat_tracks_gap)
                retreat_cost = np.maximum(0., .09 - retreat_gap) ** 2
                if retreat_cost.sum() + .02 < stop_cost.sum():
                    backup, backup_gap, stop_cost = retreat, retreat_gap, retreat_cost
            progress = s_go[-1] - start
            if self.variant == "single":
                score = progress - 1.2 * go_cost.sum()
            else:
                score = progress + .30 * resolved - 1.2 * go_cost.sum() - .85 * stop_cost.sum()
            # Avoid choosing an unsafe next step merely to gain information later.
            score -= 4.0 * max(0., -risk_stop[0]) ** 2 + 20.0 * max(0., -stop_tracks_gap[0]) ** 2
            decision = {"active": True, "speed": speed, "mode": self.variant,
                        "resolved_fraction": resolved,
                        "common_gap": float(np.min(np.minimum(risk_stop[:self.shared], stop_tracks_gap[:self.shared]))),
                        "backup_gap": float(np.min(backup_gap))}
            if best is None or score > best[0]:
                if self.capture:
                    decision.update(nominal=go.tolist(), contingency=backup.tolist(),
                                    shared_steps=self.shared, hidden=self.grid.points[hidden].tolist())
                best = score, decision
        self.last = best[1]
        return self.last
