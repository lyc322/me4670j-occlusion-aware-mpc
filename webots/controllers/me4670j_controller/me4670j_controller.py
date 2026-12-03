"""Webots controller for the ME4670J occlusion-aware MPC docking project.

This is a *reference integration*: it reuses the exact same perception / planning
modules as the 2D simulator, only the actuator and sensor interfaces are Webots'.

    sys.path -> <project>/code          (configs, simulation, planning, perception)
    wheels   -> "left wheel motor" / "right wheel motor" (velocity control)
    lidar    -> "lidar" (180 rays, 360 deg, 3 m, 1 cm noise)

Controls are solved at 10 Hz (every ``robot.dt`` seconds of simulated time) and held
between solves. The Webots world is offset with respect to the 2D map:

    x_map = x_webots + 5.0 ,   y_map = y_webots + 4.0

NOTES
* Differential drive: ``v = r (w_r + w_l) / 2``, ``w = r (w_r - w_l) / L``.
* The controller trusts the Webots compass/GPS for the pose (a real robot would use the
  odometry estimate; the 2D pipeline shows that the MPC tolerates the resulting offset).
* Webots is not installed in the environment where the 2D pipeline was validated, so this
  file is a starting point, not a verified controller. The 2D closed loop in
  ``simulation/simulator.py`` is the reference implementation.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

CODE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from configs import configs                                    # noqa: E402
from perception.occlusion import OcclusionAnalysis             # noqa: E402
from perception.tracker import Tracker                         # noqa: E402
from planning.docking import DockController                    # noqa: E402
from planning.global_planner import GlobalPlanner              # noqa: E402
from planning.mpc import MPC                                   # noqa: E402
from planning.risk_model import RiskModel                      # noqa: E402
from simulation.lidar import Lidar                             # noqa: E402
from simulation.world import World                             # noqa: E402

MAP_OFFSET = np.array([5.0, 4.0])
WHEEL_RADIUS = 0.05
WHEEL_BASE = 0.34
METHOD = "C"


class WebotsController:
    def __init__(self, robot):
        self.robot = robot
        self.cfg = configs()
        robot_cfg = self.cfg["robot"]
        self.dt = float(robot_cfg["dt"])
        self.world = World(self.cfg["map"], robot_cfg["robot_radius"],
                           robot_cfg["target_radius"])
        self.tracker = Tracker(self.cfg["perception"]["tracker"], self.world,
                               robot_cfg["target_radius"], self.dt)
        self.occlusion = OcclusionAnalysis(self.world, self.cfg["perception"]["occlusion"],
                                           robot_cfg["robot_radius"],
                                           robot_cfg["target_radius"])
        self.risk = RiskModel(self.cfg["risk"], robot_cfg)
        self.mpc = MPC(self.cfg["mpc"], robot_cfg)
        self.dock = DockController(robot_cfg)
        self.profile = dict(self.cfg["methods"][METHOD])
        self.planner = GlobalPlanner(self.world, robot_cfg["robot_radius"], 0.05, 0.06, 0.10)
        self.path = self.planner.plan(self.world.start, self.world.dock,
                                      robot_cfg["docking"]["pre_dock_distance"])
        self.lidar_model = Lidar(self.cfg["perception"]["lidar"], self.world,
                                 robot_cfg["robot_radius"])
        self.rng = np.random.default_rng(0)
        self.last_u = np.zeros(2)
        self.t = 0.0

        self.left = robot.getDevice("left wheel motor")
        self.right = robot.getDevice("right wheel motor")
        for motor in (self.left, self.right):
            motor.setPosition(float("inf"))
            motor.setVelocity(0.0)
        self.lidar = robot.getDevice("lidar")
        self.lidar.enable(int(self.dt * 1000))
        self.gps = robot.getDevice("gps")
        self.compass = robot.getDevice("compass")
        for device in (self.gps, self.compass):
            if device is not None:
                device.enable(int(self.dt * 1000))

    # ------------------------------------------------------------------ state
    def pose(self) -> np.ndarray:
        if self.gps is not None and self.compass is not None:
            p = self.gps.getValues()
            c = self.compass.getValues()
            yaw = math.atan2(-c[0], c[1])     # compass (0,1) is north in Webots
            return np.array([p[0] + MAP_OFFSET[0], p[1] + MAP_OFFSET[1], yaw])
        return np.array([self.world.start[0], self.world.start[1], 0.0])

    def scan(self, pose) -> dict:
        ranges = np.asarray(self.lidar.getRangeImage(), dtype=float)
        n = ranges.shape[0]
        angles = pose[2] + np.linspace(-np.pi, np.pi, n, endpoint=False)
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        max_range = float(np.max(ranges)) if ranges.size else 3.0
        ranges = np.where(np.isfinite(ranges), ranges, max_range)
        points = pose[:2] + ranges[:, None] * dirs
        detected = ranges < max_range - 1e-6
        return {"angles": angles, "ranges": ranges, "points": points,
                "detected": detected}

    # --------------------------------------------------------------- control
    def step(self) -> None:
        pose = self.pose()
        scan = self.scan(pose)
        dynamic = self.lidar_model.dynamic_points(scan)
        self.tracker.update(dynamic, int(self.profile.get("coast_frames", 0)))
        tracks = self.tracker.confirmed(use_velocity=bool(self.profile.get("use_velocity")))

        self.occlusion.analyse(pose[:2], self.risk.v_hidden, self.risk.horizon,
                               self.risk.reach_steps, self.dt)
        s = self.path.project(pose[:2])
        distance = float(np.linalg.norm(pose[:2] - self.world.dock[:2]))
        ref_xy, ref_th = self.path.sample(s, self.dock.reference_speed(distance),
                                          self.mpc.N, self.dt, self.world.dock)
        predicted = np.column_stack((self.mpc.last_solution[0][:, 1:],
                                     self.mpc.last_solution[0][:, -1])) \
            if self.mpc.last_solution is not None else ref_xy
        predicted[:, 0] = pose

        obs = np.zeros((len(tracks), 2, self.mpc.N))
        for i, track in enumerate(tracks):
            obs[i] = track.pos[:, None]
        radii = np.array([t.radius for t in tracks]) if tracks else np.zeros(0)
        v_cap = None
        centres = None
        if self.profile.get("occlusion"):
            envelope = self.risk.speed_envelope(self.occlusion, predicted, self.last_u[0],
                                                self.dt, self.mpc.N)
            v_cap = envelope["cap"]
            centres = envelope["centres"][None, :, :]

        result = self.mpc.solve(pose, ref_xy, ref_th, self.last_u, self.world.rect_params,
                                obs, radii, centres, v_cap)
        u = np.asarray(result["u"], dtype=float) if result["u"] is not None else np.zeros(2)
        self.last_u = u

        v, w = float(u[0]), float(u[1])
        omega_l = (v - 0.5 * w * WHEEL_BASE) / WHEEL_RADIUS
        omega_r = (v + 0.5 * w * WHEEL_BASE) / WHEEL_RADIUS
        self.left.setVelocity(float(np.clip(omega_l, -8.0, 8.0)))
        self.right.setVelocity(float(np.clip(omega_r, -8.0, 8.0)))

        if self.dock.check(pose, u, self.world.dock)["docked"]:
            print("docked at", np.round(pose, 3))
        self.t += self.dt


def main() -> None:
    from controller import Robot
    robot = Robot()
    controller = WebotsController(robot)
    timestep = int(controller.dt * 1000)
    while robot.step(timestep) != -1:
        controller.step()


if __name__ == "__main__":
    main()
