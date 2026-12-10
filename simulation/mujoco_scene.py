"""MuJoCo 3D scene and range sensing (Phase 6).

The 2D stack casts rays against the analytic rectangle map.  This module builds
the *same* map as extruded 3D boxes in MuJoCo and casts the same rays with
``mj_ray`` in 3D, so the controller can be driven by a 3D sensor without touching
any controller code (:class:`simulation.mujoco_lidar.MuJoCoLidar` is the drop-in
adapter).

What is 3D here
---------------
* the geometry: every rectangle in ``World.rects`` becomes a box, one metre tall
  (0.7 m for furniture), plus a boundary ring because the 2D ray caster stops
  rays at the map bounds;
* the sensor: one horizontal ray per LiDAR channel, cast from the sensor height;
* the rendering: a chase camera, used by ``experiments/phase6_3d.py``.

What is not 3D
--------------
The motion.  ``experiments/phase6_3d.py`` still integrates the planar
differential-drive model; there is no wheel contact and nothing can tip.  That is
stated in ``MERGE_NOTES.md`` as well.

Requires ``mujoco`` (see ``requirements-3d.txt``).  Everything else in the
repository runs without it.
"""
from __future__ import annotations

import numpy as np

SENSOR_HEIGHT = 0.24
ROBOT_HEIGHT = 0.09
WALL_HEIGHT = 1.0
FURNITURE_HEIGHT = 0.7
BOUNDARY_THICKNESS = 0.20


def _box(name, centre, size, z=None, rgba="0.42 0.45 0.52 1", material=None):
    cx, cy = centre
    half = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    z = half[2] if z is None else z
    mat = f' material="{material}"' if material else ""
    return (f'    <geom name="{name}" type="box" '
            f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
            f'pos="{cx:.4f} {-cy:.4f} {z:.4f}" rgba="{rgba}"{mat}/>')


def build_mjcf(world) -> str:
    """MuJoCo model of a :class:`simulation.world.World` (z-up, map y -> world -y)."""
    width, height = float(world.width), float(world.height)
    geoms = [_box("floor", (width / 2.0, height / 2.0), (width + 0.4, height + 0.4, 0.1),
                  z=-0.05, rgba="0.88 0.88 0.90 1", material="grid")]
    for i, rect in enumerate(world.rects):
        is_furniture = rect in getattr(world, "furniture", [])
        tall = FURNITURE_HEIGHT if is_furniture else WALL_HEIGHT
        colour = "0.52 0.38 0.22 1" if is_furniture else "0.42 0.45 0.52 1"
        geoms.append(_box(f"wall{i}", rect.center,
                          (rect.xmax - rect.xmin, rect.ymax - rect.ymin, tall),
                          rgba=colour))
    # the 2D ray caster stops rays at the map bounds, so the 3D scene needs walls
    t = BOUNDARY_THICKNESS
    for name, centre, size in (
            ("bound_s", (width / 2.0, -t / 2.0), (width + 2 * t, t, WALL_HEIGHT)),
            ("bound_n", (width / 2.0, height + t / 2.0), (width + 2 * t, t, WALL_HEIGHT)),
            ("bound_w", (-t / 2.0, height / 2.0), (t, height + 2 * t, WALL_HEIGHT)),
            ("bound_e", (width + t / 2.0, height / 2.0), (t, height + 2 * t, WALL_HEIGHT))):
        geoms.append(_box(name, centre, size))
    dock = np.asarray(world.dock, dtype=float)
    geoms.append(_box("dock", (dock[0], dock[1]), (0.4, 0.4, 0.02), z=0.01,
                      rgba="0.15 0.65 0.30 1"))
    body = "\n".join(geoms)
    return f"""<mujoco model="docking_3d">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.40 0.40 0.40" diffuse="0.65 0.65 0.65"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.86 0.88" rgb2="0.78 0.78 0.80"/>
    <material name="grid" texture="grid" texrepeat="12 10" reflectance="0.05"/>
  </asset>
  <worldbody>
{body}
    <body name="robot" pos="0 {ROBOT_HEIGHT} 0">
      <freejoint/>
      <geom name="robot_body" type="box" size="0.15 0.15 0.08"
            rgba="0.10 0.32 0.72 1" contype="0" conaffinity="0"/>
      <geom name="robot_nose" type="box" size="0.06 0.03 0.03" pos="0.17 0 0"
            rgba="0.95 0.85 0.20 1" contype="0" conaffinity="0"/>
      <camera name="chase" mode="targetbody" target="robot" pos="-2.1 1.5 2.1"/>
      <camera name="head" mode="targetbody" target="robot" pos="0 0 0.10"/>
    </body>
    <body name="obstacle" pos="100 0.3 100">
      <freejoint/>
      <geom name="obstacle_geom" type="cylinder" size="0.25 0.30"
            rgba="0.85 0.20 0.20 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


class MuJoCoScene:
    """A 3D copy of the 2D map, with 3D ray casting and a chase-camera renderer."""

    def __init__(self, world):
        import mujoco

        self.mujoco = mujoco
        self.world = world
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(world))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._robot_body = self.model.body("robot").id
        self._obstacle_body = self.model.body("obstacle").id
        # one obstacle cylinder per dynamic circle, added on demand
        self._extra_bodies = []

    # -- pose helpers -----------------------------------------------------
    def _set_body(self, body_id, xyz, yaw):
        joint_id = self.model.body_jntadr[body_id]
        adr = self.model.jnt_qposadr[joint_id]
        self.data.qpos[adr:adr + 3] = xyz
        self.data.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0,
                                           np.sin(yaw / 2.0)]
        self.mujoco.mj_forward(self.model, self.data)

    def set_robot(self, pose, height=ROBOT_HEIGHT):
        pose = np.asarray(pose, dtype=float)
        self._set_body(self._robot_body, [pose[0], -pose[1], height], float(pose[2]))

    def set_circles(self, circles=()):
        """Place the first dynamic obstacle.  The radius is the model's nominal one.

        The cylinder is built at the nominal target radius (0.25 m, the value the
        controller is told about), so a scenario that uses a different radius would
        show up as a sensor disagreement rather than being hidden here.
        """
        if not circles:
            self._set_body(self._obstacle_body, [100.0, 0.3, 100.0], 0.0)
            return
        circle = circles[0]
        centre = np.asarray(circle.center, dtype=float)
        self._set_body(self._obstacle_body, [centre[0], -centre[1], 0.30], 0.0)

    # -- sensing ----------------------------------------------------------
    def ranges(self, pose, directions, max_range: float):
        """Range per ray direction, cast in 3D from the LiDAR height."""
        pose = np.asarray(pose, dtype=float)
        origin = np.array([pose[0], -pose[1], SENSOR_HEIGHT], dtype=np.float64)
        out = np.full(len(directions), float(max_range))
        geomid = np.zeros(1, dtype=np.int32)
        for i, direction in enumerate(np.asarray(directions, dtype=float)):
            ray = np.array([direction[0], -direction[1], 0.0], dtype=np.float64)
            distance = self.mujoco.mj_ray(self.model, self.data, origin, ray,
                                          None, 1, -1, geomid)
            if distance >= 0.0:
                out[i] = min(float(distance), max_range)
        return out

    # -- rendering --------------------------------------------------------
    def render(self, pose, width=640, height=400, camera="chase",
               distance=None, elevation=None, azimuth=None):
        try:
            import mujoco
            renderer = mujoco.Renderer(self.model, height=height, width=width)
        except Exception:      # no GL context (headless runner)
            return None
        self.set_robot(pose)
        if distance is not None or elevation is not None or azimuth is not None:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [float(pose[0]), -float(pose[1]), ROBOT_HEIGHT]
            cam.distance = 4.5 if distance is None else float(distance)
            cam.elevation = 40.0 if elevation is None else float(elevation)
            cam.azimuth = 135.0 if azimuth is None else float(azimuth)
            renderer.update_scene(self.data, camera=cam)
        else:
            renderer.update_scene(self.data, camera=camera)
        frame = renderer.render()
        renderer.close()
        return frame
