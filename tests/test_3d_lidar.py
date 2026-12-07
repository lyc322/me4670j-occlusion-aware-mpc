"""3D sensor equivalence: MuJoCo rays must reproduce the 2D ray caster.

Skipped when ``mujoco`` is not installed (it is not in ``requirements.txt``; see
``requirements-3d.txt``), so the CI job stays lean.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="needs requirements-3d.txt")

from experiments import scenarios                       # noqa: E402
from simulation.mujoco_lidar import MuJoCoLidar         # noqa: E402
from simulation.mujoco_scene import MuJoCoScene         # noqa: E402
from simulation.simulator import ClosedLoopSimulator    # noqa: E402
from simulation.world import Circle                     # noqa: E402


def _sim():
    return ClosedLoopSimulator(scenarios.get("corner"), method="C", seed=0)


def test_scene_builds_from_the_2d_world():
    sim = _sim()
    scene = MuJoCoScene(sim.world)
    assert scene.model.ngeom >= len(sim.world.rects)


def test_3d_ranges_match_2d_without_targets():
    sim = _sim()
    lidar_3d = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                           sim.cfg["robot"]["robot_radius"])
    points = np.asarray(sim.path.points, dtype=float)
    for k in np.linspace(0, len(points) - 2, 4).astype(int):
        heading = float(np.arctan2(points[k + 1][1] - points[k][1],
                                   points[k + 1][0] - points[k][0]))
        pose = np.array([points[k][0], points[k][1], heading])
        r2 = sim.lidar.scan(pose)["ranges"]
        r3 = lidar_3d.scan(pose)["ranges"]
        assert np.abs(r2 - r3).max() < 1e-3, (pose, np.abs(r2 - r3).max())


def test_3d_ranges_match_2d_with_a_target():
    sim = _sim()
    lidar_3d = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                           sim.cfg["robot"]["robot_radius"])
    pose = np.array([2.0, 1.5, 0.4])
    circle = Circle(x=3.0, y=2.0, radius=0.25)
    r2 = sim.lidar.scan(pose, obstacles=(circle,))["ranges"]
    r3 = lidar_3d.scan(pose, obstacles=(circle,))["ranges"]
    assert np.abs(r2 - r3).max() < 1e-3


def test_mujoco_lidar_is_a_drop_in():
    """The closed loop must run unchanged with the 3D sensor."""
    sim = _sim()
    sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                            sim.cfg["robot"]["robot_radius"])
    result = sim.run()
    assert result["status"] in {"docked", "timeout", "collision", "mpc_failure"}
    assert result["t_steps"] > 0
