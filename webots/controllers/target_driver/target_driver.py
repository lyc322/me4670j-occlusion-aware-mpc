"""Supervisor controller: drives the cylindrical targets of the Webots scene.

The waypoint schedules are the ones from ``experiments/scenarios.py`` (``corner``
scene). The solver only ever sees the LiDAR returns produced by these cylinders, so the
perception chain is exercised exactly as in the 2D simulator.

Enable it in the Webots scene (``webots/arena.wbt``): the ``target_driver`` Robot is
already present with ``supervisor TRUE``.
"""
from __future__ import annotations

import math

import numpy as np

TARGETS = {
    "TARGET0": {"waypoints": [[5.4, 5.4], [6.2, 4.4], [7.0, 3.6], [6.9, 2.2], [5.0, 1.0]],
                "speed": 0.50, "mode": "pingpong", "delay": 7.5},
}

OFFSET = np.array([5.0, 4.0])


def arc_position(waypoints: np.ndarray, arc: float) -> np.ndarray:
    seg = np.diff(waypoints, axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    arc = float(np.clip(arc, 0.0, cumulative[-1]))
    index = int(np.searchsorted(cumulative, arc, side="right") - 1)
    index = min(index, len(lengths) - 1)
    direction = seg[index] / max(lengths[index], 1e-9)
    return waypoints[index] + direction * (arc - cumulative[index])


def main() -> None:
    from controller import Supervisor
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    t = 0.0
    devices = {}
    for name, spec in TARGETS.items():
        device = robot.getFromDef(name)
        devices[name] = (device, np.asarray(spec["waypoints"], dtype=float),
                         spec["speed"], spec["mode"], spec["delay"], device.getField("translation"))
    while robot.step(timestep) != -1:
        t += timestep / 1000.0
        for name, (device, waypoints, speed, mode, delay, field) in devices.items():
            s = max(0.0, (t - delay) * speed)
            if mode == "pingpong":
                period = 2.0 * float(np.sum(np.linalg.norm(np.diff(waypoints, axis=0),
                                                           axis=1)))
                phase = s % period
                s = phase if phase <= period / 2 else period - phase
            position = arc_position(waypoints, s) - OFFSET
            field.setSFVec3f([float(position[0]), float(position[1]), 0.35])


if __name__ == "__main__":
    main()
