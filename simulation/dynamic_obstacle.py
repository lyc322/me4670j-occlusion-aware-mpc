"""Dynamic obstacles: human-like motion along a polyline.

A target walks a polyline with

* a **per-segment target speed** (``speeds``), reached through a trapezoidal
  acceleration/deceleration profile with a finite ``accel`` - so the Kalman filter's
  constant-velocity model is *wrong* whenever the target speeds up, slows down or
  turns, which is exactly what makes the prediction-based method B realistic-hard,
* an optional **pause** at every waypoint (a person that stops to look around and then
  continues; at the two ends of a ``pingpong`` walk this is the turn-around stop),
* an optional **lateral sway** (``jitter``, ``jitter_freq``): a small sinusoidal offset
  along the path normal, so the target does not walk a perfect line - the tracker sees
  a real (non-constant) velocity signal.

Modes: ``pingpong`` (walk the polyline, stop, walk back - the default), ``stop`` (park
at the last waypoint) and ``loop`` (teleport back to the first waypoint).

The whole time -> arc-length relation is pre-computed once at construction as a
piecewise table (5 ms resolution), so ``state_at()`` is a table lookup - the controller
never gets a privileged analytic answer, it only ever sees LiDAR returns.
"""
from __future__ import annotations

import numpy as np

from .world import Circle

PROFILE_DT = 0.005


def _trapezoid(v_start: float, v_cruise: float, v_end: float, distance: float,
               accel: float | None, dt: float = PROFILE_DT):
    """Time/arc/speed samples for one straight segment.

    Returns arrays ``(t, s, v)`` starting at ``(0, 0, v_start)`` with the arc length
    integrated up to ``distance``; the speed follows a trapezoid (or triangle when the
    segment is too short to reach ``v_cruise``) and ends at ``v_end``.
    """
    distance = float(max(distance, 0.0))
    v_start = float(max(v_start, 0.0))
    v_end = float(max(v_end, 0.0))
    v_cruise = float(max(v_cruise, 0.0))
    if distance <= 1e-9:
        return (np.array([0.0]), np.array([0.0]), np.array([v_start]))
    if accel is None or accel <= 1e-9:
        # instantaneous speed changes, constant cruise speed
        v = min(v_cruise, distance / dt)
        n = max(1, int(np.ceil(distance / max(v * dt, 1e-9))))
        steps = np.linspace(0.0, distance, n + 1)
        t = steps / max(v, 1e-9)
        return t, steps, np.full(n + 1, v)

    a = float(accel)
    # brake to a stop / to the next cruise speed before the waypoint
    d_acc = max(0.0, (v_cruise ** 2 - v_start ** 2) / (2.0 * a))
    d_dec = max(0.0, (v_cruise ** 2 - v_end ** 2) / (2.0 * a))
    if d_acc + d_dec <= distance + 1e-9:
        v_peak = v_cruise
        d_cruise = distance - d_acc - d_dec
    else:                                    # triangular profile
        v_peak = float(np.sqrt(max((2.0 * a * distance + v_start ** 2 + v_end ** 2) / 2.0,
                                  1e-12)))
        v_peak = max(v_peak, v_start, v_end)
        d_acc = max(0.0, (v_peak ** 2 - v_start ** 2) / (2.0 * a))
        d_dec = max(0.0, (v_peak ** 2 - v_end ** 2) / (2.0 * a))
        d_cruise = 0.0

    ts, ss, vs = [0.0], [0.0], [v_start]
    t = s = 0.0
    v = v_start

    def push(v_new: float, ds: float, dt_step: float) -> None:
        nonlocal t, s, v
        t += dt_step
        s += ds
        v = v_new
        ts.append(t)
        ss.append(s)
        vs.append(v)

    # ---- accelerate from v_start to v_peak
    while v < v_peak - 1e-9:
        v_new = min(v + a * dt, v_peak)
        ds = 0.5 * (v + v_new) * dt
        if s + ds > d_acc + 1e-9 and d_cruise > 0.0:
            ds = max(d_acc - s, 0.0)
            if ds <= 1e-9:
                break
            v_new = float(np.sqrt(max(v ** 2 + 2.0 * a * ds, 0.0)))
        push(v_new, ds, dt)
        if t > 1e4:
            break
    # ---- cruise
    remaining = d_cruise
    while remaining > 1e-9:
        ds = min(v_peak * dt, remaining)
        push(v_peak, ds, ds / max(v_peak, 1e-9))
        remaining -= ds
        if t > 1e4:
            break
    # ---- decelerate from v_peak to v_end
    while v > v_end + 1e-9:
        v_new = max(v - a * dt, v_end)
        ds = 0.5 * (v + v_new) * dt
        if s + ds > distance:
            ds = max(distance - s, 0.0)
            v_new = float(np.sqrt(max(v_end ** 2 + 2.0 * a * ds, 0.0)))
        push(v_new, ds, dt)
        if t > 1e4:
            break
    # ---- close the tiny numerical gap to the exact segment length
    if s < distance - 1e-9:
        push(v_end, distance - s, (distance - s) / max(v_end, 1e-9))
    return np.array(ts), np.array(ss), np.array(vs)


class DynamicTarget:
    def __init__(self, radius: float, waypoints, speed: float = 0.5,
                 mode: str = "pingpong", delay: float = 0.0, name: str = "target",
                 speeds=None, accel: float | None = None, pause: float = 0.0,
                 jitter: float = 0.0, jitter_freq: float = 0.4):
        self.radius = float(radius)
        self.waypoints = np.asarray(waypoints, dtype=float)
        if self.waypoints.ndim != 2 or self.waypoints.shape[1] != 2:
            raise ValueError("waypoints must be a list of [x, y] pairs")
        self.speed = float(speed)                # nominal speed (used if speeds is None)
        self.mode = mode
        self.delay = float(delay)
        self.name = name
        self.accel = None if accel is None else float(accel)
        self.pause = float(max(pause, 0.0))
        self.jitter = float(max(jitter, 0.0))
        self.jitter_freq = float(jitter_freq)

        seg = np.diff(self.waypoints, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.length = float(self.seg_len.sum())
        self.arc = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.seg_dir = seg / np.maximum(self.seg_len[:, None], 1e-9)
        n_seg = self.seg_len.shape[0]
        if speeds is None:
            self.speeds = np.full(n_seg, self.speed)
        else:
            self.speeds = np.asarray(speeds, dtype=float).reshape(-1)
            if self.speeds.size == 1:
                self.speeds = np.full(n_seg, float(self.speeds[0]))
            if self.speeds.size != n_seg:
                raise ValueError(f"speeds needs {n_seg} entries, got {self.speeds.size}")

        self._build_cycle()

    # ------------------------------------------------------------------ profile
    def _one_way(self, points: np.ndarray, speeds: np.ndarray):
        """Time/arc/speed over the given polyline (arc measured from its start)."""
        ts, ss, vs = [0.0], [0.0], [0.0]
        s_off = t_off = 0.0
        v_start = 0.0
        seg_len = np.linalg.norm(np.diff(points, axis=0), axis=1)
        for i in range(len(seg_len)):
            last = i == len(seg_len) - 1
            # stop at every intermediate waypoint only if a pause was requested;
            # always stop at the far end of the one-way trip (turn-around).
            v_end = 0.0 if (last or self.pause > 0.0) else float(min(speeds[i], speeds[i + 1]))
            t, s, v = _trapezoid(v_start, float(speeds[i]), v_end, float(seg_len[i]),
                                 self.accel)
            ts.extend((t_off + t[1:]).tolist())
            ss.extend((s_off + s[1:]).tolist())
            vs.extend(v[1:].tolist())
            s_off += float(seg_len[i])
            t_off += float(t[-1])
            v_start = float(v[-1])
            if self.pause > 0.0 and not last:
                n = int(round(self.pause / PROFILE_DT))
                for _ in range(n):
                    t_off += PROFILE_DT
                    ts.append(t_off)
                    ss.append(s_off)
                    vs.append(0.0)
                v_start = 0.0
        return np.array(ts), np.array(ss), np.array(vs)

    def _build_cycle(self) -> None:
        t_f, s_f, v_f = self._one_way(self.waypoints, self.speeds)
        forward = (t_f, s_f, v_f, np.full_like(t_f, 1.0))
        if self.mode == "stop":
            hold = int(round(max(self.pause, 1.0) / PROFILE_DT))
            t = t_f[-1] + np.arange(1, hold + 1) * PROFILE_DT
            self._tc = np.concatenate([t_f, t])
            self._sc = np.concatenate([s_f, np.full(hold, s_f[-1])])
            self._vc = np.concatenate([v_f, np.zeros(hold)])
            self._sg = np.concatenate([forward[3], np.ones(hold)])
            self._period = float(self._tc[-1])
            self._folding = "clamp"
            return
        if self.mode == "loop":
            self._tc, self._sc, self._vc, self._sg = (t_f, s_f, v_f, forward[3])
            self._period = float(t_f[-1])
            self._folding = "wrap"
            return
        # ---- pingpong: forward walk, turn-around stop, backward walk, stop
        t_b, s_b, v_b = self._one_way(self.waypoints[::-1], self.speeds[::-1])
        ts, ss, vs, sg = [t_f], [s_f], [v_f], [np.ones_like(t_f)]
        t_c = float(t_f[-1])
        if self.pause > 0.0:
            hold = int(round(self.pause / PROFILE_DT))
            t_c += np.arange(1, hold + 1) * PROFILE_DT
            ts.append(t_c)
            ss.append(np.full(hold, s_f[-1]))
            vs.append(np.zeros(hold))
            sg.append(np.ones(hold))
        else:
            t_c = np.array([t_c])
        t_c = float(t_c[-1])
        ts.append(t_c + t_b[1:])
        ss.append(self.length - s_b[1:])
        vs.append(v_b[1:])
        sg.append(-np.ones_like(t_b[1:]))
        t_c = float((t_c + t_b[1:])[-1])
        if self.pause > 0.0:
            hold = int(round(self.pause / PROFILE_DT))
            t_tail = t_c + np.arange(1, hold + 1) * PROFILE_DT
            ts.append(t_tail)
            ss.append(np.zeros(hold))
            vs.append(np.zeros(hold))
            sg.append(-np.ones(hold))
        self._tc = np.concatenate(ts)
        self._sc = np.concatenate(ss)
        self._vc = np.concatenate(vs)
        self._sg = np.concatenate(sg)
        self._period = float(self._tc[-1])
        self._folding = "wrap"

    # -------------------------------------------------------------------- state
    def _at(self, t: float):
        """(signed arc, speed magnitude, direction sign) at time ``t``."""
        tt = float(t) - self.delay
        if tt <= 0.0:
            return 0.0, 0.0, 1.0
        if self._folding == "clamp":
            tt = min(tt, self._period - 1e-9)
        else:
            tt = tt % self._period
        s = float(np.interp(tt, self._tc, self._sc))
        v = float(np.interp(tt, self._tc, self._vc))
        idx = int(np.searchsorted(self._tc, tt, side="right") - 1)
        idx = min(max(idx, 0), len(self._sg) - 1)
        return s, v, float(self._sg[idx])

    def _segment_at(self, s: float) -> int:
        idx = int(np.searchsorted(self.arc, s, side="right") - 1)
        return min(max(idx, 0), self.seg_len.shape[0] - 1)

    def state_at(self, t: float) -> dict:
        active = t >= self.delay
        if not active:
            pos = self.waypoints[0].copy()
            return {"pos": pos, "vel": np.zeros(2), "arc": 0.0, "active": False,
                    "name": self.name, "speed": 0.0, "direction": 1.0}
        s, v, sign = self._at(t)
        s = float(np.clip(s, 0.0, self.length))
        idx = self._segment_at(s)
        u = self.seg_dir[idx]
        pos = self.waypoints[idx] + u * (s - self.arc[idx])
        vel = sign * v * u
        if self.jitter > 0.0:
            # Lateral sway, tapered by sin^2(pi*frac) so that both the offset and its
            # time derivative vanish at every waypoint: otherwise the sway direction
            # would flip discontinuously at a corner and teleport the target by up to
            # 2*jitter in one frame (which the tracker would read as a ~1 m/s spike).
            frac = float(np.clip((s - self.arc[idx]) / max(self.seg_len[idx], 1e-9), 0.0, 1.0))
            taper = float(np.sin(np.pi * frac) ** 2)
            taper_dot = float(np.pi * np.sin(2.0 * np.pi * frac)) * sign * v / max(
                self.seg_len[idx], 1e-9)
            normal = np.array([-u[1], u[0]])
            phase = 2.0 * np.pi * self.jitter_freq * (float(t) - self.delay)
            omega = 2.0 * np.pi * self.jitter_freq
            pos = pos + self.jitter * taper * np.sin(phase) * normal
            vel = vel + self.jitter * (taper_dot * np.sin(phase) + taper * omega * np.cos(phase)) * normal
        return {"pos": pos, "vel": vel, "arc": s, "active": True, "name": self.name,
                "speed": float(np.linalg.norm(vel)), "direction": sign}

    def circle_at(self, t: float) -> Circle | None:
        state = self.state_at(t)
        if not state["active"]:
            return None
        return Circle(float(state["pos"][0]), float(state["pos"][1]), self.radius)


class TargetSet:
    """A small collection of targets with the helpers the simulator needs."""

    def __init__(self, targets=()):
        self.targets = list(targets)

    def __len__(self):
        return len(self.targets)

    def __iter__(self):
        return iter(self.targets)

    def circles(self, t: float) -> list[Circle]:
        out = []
        for target in self.targets:
            circle = target.circle_at(t)
            if circle is not None:
                out.append(circle)
        return out

    def truth(self, t: float) -> list[dict]:
        """Ground-truth states - for the simulator and the evaluation only."""
        out = []
        for target in self.targets:
            state = target.state_at(t)
            if state["active"]:
                out.append(state)
        return out

    @classmethod
    def from_specs(cls, specs, default_radius: float) -> "TargetSet":
        return cls([DynamicTarget(radius=s.get("radius", default_radius),
                                  waypoints=s["waypoints"],
                                  speed=s.get("speed", 0.5),
                                  mode=s.get("mode", "pingpong"),
                                  delay=s.get("delay", 0.0),
                                  name=s.get("name", f"target_{i}"),
                                  speeds=s.get("speeds"),
                                  accel=s.get("accel"),
                                  pause=s.get("pause", 0.0),
                                  jitter=s.get("jitter", 0.0),
                                  jitter_freq=s.get("jitter_freq", 0.4))
                    for i, s in enumerate(specs or [])])
