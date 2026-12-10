"""A small 3D gallery for the whole project: scenes composed from primitives.

``MuJoCoScene`` renders one map with one robot and one obstacle. The demos here
need more: a scan as point markers, a crowd of moving cylinders, a row of flat
tiles marking an occluded region, dotted lines along routes. Rebuilding a scene for
every prop would be slow, so the gallery builds one MuJoCo model up front with
fixed pools of movable geoms (cylinders, markers, tiles) and then moves them around
between frames by writing ``model.geom_pos``.

Coordinates follow the rest of the 3D code: MuJoCo is z-up, the plan's y axis is
flipped, so a plan point (x, y) sits at world (x, -y).

    gallery = Gallery(world, cylinders=16, markers=400, tiles=200)
    gallery.set_markers(scan_points, colour=(0.1, 0.6, 0.3, 1))
    frame = gallery.render(pose, distance=6.0, elevation=-40.0)
"""
from __future__ import annotations

import numpy as np

SLAB = 0.25
WALL_HEIGHT = 1.0
ROBOT_HEIGHT = 0.09


def _box_geom(name, centre_xy, size, z, rgba, material=None):
    half = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    mat = f' material="{material}"' if material else ""
    return (f'    <geom name="{name}" type="box" pos="{centre_xy[0]:.4f} '
            f'{-centre_xy[1]:.4f} {z:.4f}" size="{half[0]:.4f} {half[1]:.4f} '
            f'{half[2]:.4f}" rgba="{rgba}"{mat}/>')


class Gallery:
    """Walls and floor from a ``World``, plus pools of movable props."""

    def __init__(self, world, cylinders: int = 16, markers: int = 400,
                 tiles: int = 200):
        import mujoco

        self.mujoco = mujoco
        self.n_cylinders = cylinders
        self.n_markers = markers
        self.n_tiles = tiles
        xml = self._build(world)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.cylinder_ids = [self.model.geom(f"cyl{i}").id for i in range(cylinders)]
        self.marker_ids = [self.model.geom(f"mk{i}").id for i in range(markers)]
        self.tile_ids = [self.model.geom(f"tl{i}").id for i in range(tiles)]

    # -- model ------------------------------------------------------------
    def _build(self, world) -> str:
        geoms = []
        geoms.append(_box_geom("slab", (world.width / 2, world.height / 2),
                               (world.width + 0.6, world.height + 0.6, SLAB),
                               -SLAB / 2, "0.88 0.88 0.90 1", material="grid"))
        for i, rect in enumerate(world.rects):
            height = getattr(rect, "height", WALL_HEIGHT)
            geoms.append(_box_geom(
                f"w{i}", (rect.center[0], rect.center[1]),
                (rect.half[0] * 2, rect.half[1] * 2, height),
                height / 2, "0.42 0.45 0.52 1"))
        for i in range(self.n_cylinders):
            geoms.append(
                f'    <geom name="cyl{i}" type="cylinder" size="0.25 0.45" '
                f'pos="100 {-i * 0.5} 0.45" rgba="0.85 0.20 0.25 1" '
                f'contype="0" conaffinity="0"/>')
        for i in range(self.n_markers):
            geoms.append(
                f'    <geom name="mk{i}" type="sphere" size="0.035" '
                f'pos="100 {-i * 0.2} 0.05" rgba="0.10 0.60 0.30 1" '
                f'contype="0" conaffinity="0"/>')
        for i in range(self.n_tiles):
            geoms.append(
                f'    <geom name="tl{i}" type="box" size="0.09 0.09 0.01" '
                f'pos="100 {-i * 0.1} 0.02" rgba="0.80 0.45 0.10 0.55" '
                f'contype="0" conaffinity="0"/>')
        bodies = f"""    <body name="robot" pos="1 0 0">
      <freejoint/>
      <geom type="box" size="0.15 0.15 0.08" rgba="0.10 0.32 0.72 1"
            contype="0" conaffinity="0"/>
      <geom type="box" size="0.06 0.03 0.03" pos="0.17 0 0"
            rgba="0.95 0.85 0.20 1" contype="0" conaffinity="0"/>
    </body>"""
        return f"""<mujoco model="gallery">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="1400" offheight="900"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.62 0.62 0.62"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.86 0.88" rgb2="0.78 0.78 0.80"/>
    <material name="grid" texture="grid" texrepeat="12 10" reflectance="0.05"/>
  </asset>
  <worldbody>
{chr(10).join(geoms)}
{bodies}
  </worldbody>
</mujoco>
"""

    # -- props ------------------------------------------------------------
    def clear(self):
        """Park every movable prop far outside the map."""
        for i, geom_id in enumerate(self.cylinder_ids):
            self.model.geom_pos[geom_id] = [100.0, -i * 0.5, 0.45]
        for i, geom_id in enumerate(self.marker_ids):
            self.model.geom_pos[geom_id] = [100.0, -i * 0.2, 0.05]
        for i, geom_id in enumerate(self.tile_ids):
            self.model.geom_pos[geom_id] = [100.0, -i * 0.1, 0.02]

    def set_cylinders(self, points, radius=0.25, height=0.5, colour=(0.85, 0.20, 0.25, 1)):
        if self.n_cylinders == 0:
            return
        count = min(len(points), self.n_cylinders)
        for i, (x, y) in enumerate(list(points)[:count]):
            geom_id = self.cylinder_ids[i]
            self.model.geom_size[geom_id] = [radius, height / 2, 0.0]
            self.model.geom_rgba[geom_id] = colour
            self.model.geom_pos[geom_id] = [x, -y, height / 2]

    def set_markers(self, points, z=0.05, size=0.035, colour=(0.10, 0.60, 0.30, 1)):
        count = min(len(points), self.n_markers)
        for i, point in enumerate(list(points)[:count]):
            geom_id = self.marker_ids[i]
            self.model.geom_size[geom_id] = [size, size, size]
            self.model.geom_rgba[geom_id] = colour
            self.model.geom_pos[geom_id] = [point[0], -point[1], z]

    def set_tiles(self, points, size=0.09, colour=(0.80, 0.45, 0.10, 0.55)):
        count = min(len(points), self.n_tiles)
        for i, point in enumerate(list(points)[:count]):
            geom_id = self.tile_ids[i]
            self.model.geom_size[geom_id] = [size, size, 0.01]
            self.model.geom_rgba[geom_id] = colour
            self.model.geom_pos[geom_id] = [point[0], -point[1], 0.03]

    # -- camera and rendering ---------------------------------------------
    def set_robot(self, pose, height=ROBOT_HEIGHT):
        body = self.model.body("robot")
        adr = self.model.jnt_qposadr[self.model.body_jntadr[body.id]]
        self.data.qpos[adr:adr + 3] = [float(pose[0]), -float(pose[1]), height]
        theta = float(pose[2])
        self.data.qpos[adr + 3:adr + 7] = [np.cos(theta / 2), 0.0, 0.0,
                                           np.sin(theta / 2)]

    def render(self, pose=None, width=720, height=460, distance=6.0,
               elevation=-40.0, azimuth=135.0, lookat=None, shadows=False):
        import mujoco

        try:
            renderer = mujoco.Renderer(self.model, height=height, width=width)
        except Exception:                      # no GL context
            return None
        if pose is not None:
            self.set_robot(pose)
        mujoco.mj_forward(self.model, self.data)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        if lookat is None:
            pose = np.asarray(pose if pose is not None else [5.0, 4.0, 0.0], dtype=float)
            lookat = (float(pose[0]), -float(pose[1]), 0.35)
        camera.lookat[:] = list(lookat)
        camera.distance = float(distance)
        camera.elevation = float(elevation)
        camera.azimuth = float(azimuth)
        renderer.update_scene(self.data, camera=camera)
        frame = renderer.render()
        renderer.close()
        return frame
