"""Multi-level houses: floors with height, connected by a lift.

The guide's map is one plan view.  This module stacks plans instead: every level
is an ordinary floor plan from ``simulation/floorplan.py``, with its own walls,
furniture and dock, and the only way between levels is a lift - which is what
indoor delivery robots actually use, and avoids pretending a 3 m rise can be
climbed as a ramp.

Consequences that matter for the controller:

* a robot on level k can only move inside level k's map; the other floor's
  obstacles do not constrain it and its own obstacles do not constrain the floor
  above;
* the lift is a *task node*, not free space: driving into it ends the level's
  episode, and the vertical transfer costs energy and time that a flat navigation
  estimate would miss;
* the height difference is what the 3D scene shows and what the lift's energy
  term charges for (``DriveModel.climb_energy_wh``).

Levels are generated deterministically from the seed, each with a different
sub-seed, and every level is checked to be plannable before it is returned.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from experiments.scenarios import Scenario
from planning.global_planner import GlobalPlanner
from simulation.floorplan import (
    generate_floorplan, place_furniture, _segment_box_distance, _touches_door,
)
from simulation.world import World

FLOOR_HEIGHT = 3.0
SLAB_THICKNESS = 0.25
WALL_HEIGHT = 2.5


@dataclass
class Level:
    index: int
    height: float
    walls: list[list[float]]
    furniture: list[list[float]]
    start: tuple[float, float, float]
    dock: tuple[float, float, float]
    lift_xy: tuple[float, float]

    def map_overrides(self, width: float = 10.0, height: float = 8.0) -> dict:
        return {"width": width, "height": height,
                "walls": [list(w) for w in self.walls],
                "furniture": [list(f) for f in self.furniture],
                "dock": list(self.dock), "start": list(self.start)}


@dataclass
class Lift:
    xy: tuple[float, float]           # centre of the cabin, in plan coordinates
    width: float = 1.3
    depth: float = 1.3
    travel_s: float = 12.0
    delta_height: float = FLOOR_HEIGHT
    efficiency: float = 0.55

    @property
    def centre(self):
        return np.array(self.xy, dtype=float)

    def energy_wh(self, drive) -> float:
        return drive.climb_energy_wh(self.delta_height, self.efficiency)


@dataclass
class MultiLevelHouse:
    seed: int
    levels: list[Level] = field(default_factory=list)
    lift: Lift = field(default_factory=lambda: Lift((5.0, 4.0)))

    @property
    def heights(self):
        return [level.height for level in self.levels]

    def scenario(self, level_index: int, name: str | None = None) -> Scenario:
        level = self.levels[level_index]
        return Scenario(
            name=name or f"house_{self.seed}_L{level_index}",
            description=(f"level {level_index} of a {len(self.levels)}-floor house "
                         f"(height {level.height:.1f} m)"),
            start=tuple(level.start),
            dock=tuple(level.dock),
            walls=[list(w) for w in level.walls],
            furniture=[list(f) for f in level.furniture],
            targets=[],
            tags=("static", "multilevel"),
        )

    def mission_energy_wh(self, drive, floor_energies) -> dict:
        lift = self.lift.energy_wh(drive)
        total = sum(floor_energies) + lift
        return {"floors_wh": [round(e, 4) for e in floor_energies],
                "lift_wh": round(lift, 4),
                "total_wh": round(total, 4)}


def _add_pillars(plan, rng, count: int, size: float = 0.28):
    """Extra clutter: square pillars standing in room corners."""
    added = []
    rooms = [(r, c) for r in range(plan.rows) for c in range(plan.cols)]
    rng.shuffle(rooms)
    for r, c in rooms[:count]:
        xmin, ymin, xmax, ymax = plan.cell_rects[r * plan.cols + c]
        sx = 1 if rng.random() < 0.5 else -1
        sy = 1 if rng.random() < 0.5 else -1
        cx = (xmax - 0.45 - size / 2) if sx > 0 else (xmin + 0.45 + size / 2)
        cy = (ymax - 0.45 - size / 2) if sy > 0 else (ymin + 0.45 + size / 2)
        box = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]
        if any(_touches_door(box, door, 1.0) for door in plan.doors):
            continue
        plan.furniture.append(box)
        added.append(box)
    return added


def _plannable(level: Level, robot_radius: float = 0.17) -> bool:
    world = World(level.map_overrides(), robot_radius, 0.25)
    planner = GlobalPlanner(world, robot_radius, 0.05, 0.06)
    path = planner.plan(world.start, world.dock, 0.55)
    return path is not None


def generate_multilevel_house(seed: int, floors: int = 2, cols: int = 4, rows: int = 3,
                              pillars: int = 4) -> MultiLevelHouse:
    """Stack ``floors`` generated plans; connect them with one lift."""
    house = MultiLevelHouse(seed=int(seed))
    for k in range(floors):
        rng = np.random.default_rng(int(seed) * 131 + k * 17 + 5)
        plan = generate_floorplan(int(seed) * 977 + k, cols=cols, rows=rows)
        # the lift lives in a room that is neither the start nor the dock, and is
        # the same plan-location on every floor so the shaft lines up
        if k == 0:
            # the shaft position is chosen once, on the ground floor: every floor
            # shares the same block grid, so the same plan point is inside the
            # corresponding room on the floor above, and a lift that did not line up
            # would be useless
            candidates = [room.index for room in plan.rooms
                          if room.index not in (plan.start_room, plan.dock_room)]
            lift_room = candidates[int(rng.integers(0, len(candidates)))] if candidates \
                else plan.start_room
            house.lift = Lift(xy=tuple(float(v) for v in plan.room_centre(lift_room)))
        lift_xy = tuple(float(v) for v in house.lift.xy)
        lift_room = plan.room_of(np.asarray(lift_xy))

        # richer rooms: pillars, then furniture that keeps clear of the lift
        route = np.asarray([plan.room_centre(plan.start_room), lift_xy,
                            plan.room_centre(lift_room), plan.room_centre(plan.dock_room)],
                           dtype=float)
        _add_pillars(plan, rng, pillars)
        place_furniture(plan, [route], int(seed) + k, door_width=1.0)
        level = Level(index=k, height=k * FLOOR_HEIGHT,
                      walls=[list(w) for w in plan.walls],
                      furniture=[list(f) for f in plan.furniture],
                      start=tuple(plan.start), dock=tuple(plan.dock),
                      lift_xy=lift_xy)
        if not _plannable(level):
            # drop the last few pieces of furniture until the level is drivable
            while level.furniture and not _plannable(level):
                level.furniture.pop()
        house.levels.append(level)
    return house


# ------------------------------------------------------------------ 3D
def build_mjcf(house: MultiLevelHouse, robot_radius: float = 0.17) -> str:
    """Stacked floors, the lift shaft and one robot body per level."""
    geoms = []
    width = max(max(w[2] for w in level.walls) for level in house.levels)
    height = max(max(w[3] for w in level.walls) for level in house.levels)
    for level in house.levels:
        z0 = level.height
        geoms.append(_box(f"slab{level.index}", (width / 2, height / 2),
                          (width + 0.4, height + 0.4, SLAB_THICKNESS),
                          z=z0 - SLAB_THICKNESS / 2, rgba="0.80 0.84 0.92 0.28",
                          material="grid"))
        for i, (xmin, ymin, xmax, ymax) in enumerate(level.walls):
            geoms.append(_box(f"w{level.index}_{i}",
                              (0.5 * (xmin + xmax), 0.5 * (ymin + ymax)),
                              (xmax - xmin, ymax - ymin, WALL_HEIGHT),
                              z=z0 + WALL_HEIGHT / 2, rgba="0.42 0.45 0.52 1"))
        for i, (xmin, ymin, xmax, ymax) in enumerate(level.furniture):
            geoms.append(_box(f"f{level.index}_{i}",
                              (0.5 * (xmin + xmax), 0.5 * (ymin + ymax)),
                              (xmax - xmin, ymax - ymin, 0.7),
                              z=z0 + 0.35, rgba="0.52 0.38 0.22 1"))
        dock = level.dock
        geoms.append(_box(f"dock{level.index}", (dock[0], dock[1]), (0.4, 0.4, 0.02),
                          z=z0 + 0.01, rgba="0.15 0.65 0.30 1"))
    # lift shaft: four thin walls through every floor, plus cabins
    lx, ly = house.lift.xy
    half = house.lift.width / 2.0
    total_h = max(house.heights) + FLOOR_HEIGHT
    for name, centre, size in (
            ("shaft_w", (lx - half, ly), (0.08, house.lift.depth, total_h)),
            ("shaft_e", (lx + half, ly), (0.08, house.lift.depth, total_h)),
            ("shaft_s", (lx, ly - half), (house.lift.width, 0.08, total_h)),
            ("shaft_n", (lx, ly + half), (house.lift.width, 0.08, total_h))):
        geoms.append(_box(name, centre, size, z=total_h / 2, rgba="0.30 0.62 0.85 1"))
    bodies = []
    for level in house.levels:
        bodies.append(f"""    <body name="robot{level.index}" pos="1 {level.height + 0.09} -1">
      <freejoint/>
      <geom name="body{level.index}" type="box" size="0.15 0.15 0.08"
            rgba="0.10 0.32 0.72 1" contype="0" conaffinity="0"/>
      <geom name="nose{level.index}" type="box" size="0.06 0.03 0.03" pos="0.17 0 0"
            rgba="0.95 0.85 0.20 1" contype="0" conaffinity="0"/>
    </body>""")
    return f"""<mujoco model="multilevel_house">
  <compiler angle="radian" inertiafromgeom="true"/>
  <option timestep="0.01" gravity="0 0 0"/>
  <visual>
    <global offwidth="1600" offheight="1000"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.62 0.62 0.62"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.86 0.86 0.88" rgb2="0.78 0.78 0.80"/>
    <material name="grid" texture="grid" texrepeat="12 10" reflectance="0.05"/>
  </asset>
  <worldbody>
{chr(10).join(geoms)}
{chr(10).join(bodies)}
  </worldbody>
</mujoco>
"""


def _box(name, centre, size, z=None, rgba="0.42 0.45 0.52 1", material=None):
    cx, cy = centre
    half = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    z = half[2] if z is None else z
    mat = f' material="{material}"' if material else ""
    return (f'    <geom name="{name}" type="box" '
            f'size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
            f'pos="{cx:.4f} {-cy:.4f} {z:.4f}" rgba="{rgba}"{mat}/>')


class MultiLevelScene:
    """Render the stacked house; the robot is placed on a chosen level."""

    def __init__(self, house: MultiLevelHouse):
        import mujoco

        self.mujoco = mujoco
        self.house = house
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(house))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    def set_robot(self, level_index: int, pose):
        mujoco = self.mujoco
        body = self.model.body(f"robot{level_index}")
        adr = self.model.jnt_qposadr[self.model.body_jntadr[body.id]]
        height = self.house.levels[level_index].height + 0.09
        self.data.qpos[adr:adr + 3] = [float(pose[0]), -float(pose[1]), height]
        theta = float(pose[2])
        self.data.qpos[adr + 3:adr + 7] = [np.cos(theta / 2), 0.0, 0.0,
                                           np.sin(theta / 2)]
        mujoco.mj_forward(self.model, self.data)

    def render_overview(self, width=1200, height=760, azimuth: float = 130.0,
                        elevation: float = 34.0, distance: float = 14.5,
                        lookat=(5.0, -4.0, 1.9)):
        try:
            import mujoco
            renderer = mujoco.Renderer(self.model, height=height, width=width)
        except Exception:
            return None
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = list(lookat)
        camera.distance = distance
        camera.azimuth = azimuth
        camera.elevation = elevation
        renderer.update_scene(self.data, camera=camera)
        frame = renderer.render()
        renderer.close()
        return frame
