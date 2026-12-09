"""The gauntlet: a deliberately brutal house.

The normal generator makes a house that a robot can usually get through. This one
is built to be hard on purpose, and the difficulty is *measured* rather than
claimed:

* rooms are single blocks, so the house is a warren of small rooms joined by many
  doorways instead of a few big halls;
* the robot has to cross the whole map, because start and dock are forced into
  opposite corners;
* up to fourteen things move at once - fast people on loop routes plus slower
  carts shuttling inside rooms - with staggered delays so that several of them
  cross the robot's corridor at the same time.

``generate_gauntlet`` returns the plan, the target specs and a difficulty report
(targets per square metre, how many targets cross the robot's route, the narrowest
doorway). ``gauntlet_scenario`` wraps it as an ordinary Scenario, so nothing
downstream needs to know the house was built to be unpleasant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.scenarios import target
from simulation.behaviors import BEHAVIORS, build_movers, random_room_walk, sample_behavior
from simulation.dynamic_obstacle import DynamicTarget
from simulation.floorplan import generate_floorplan, place_furniture


@dataclass
class Gauntlet:
    plan: object
    specs: list
    difficulty: dict

    def scenario(self, name: str = "gauntlet"):
        return self.plan.scenario(name, npcs=self.specs,
                                  description="high-density gauntlet house",
                                  tags=("dynamic", "floorplan", "gauntlet"))


def _force_corners(plan):
    """Put the start in the bottom-left room and the dock in the top-right one."""
    def sw_distance(room):
        xmin, ymin, _xmax, _ymax = room.bbox(plan.block)
        return xmin + ymin

    def ne_distance(room):
        _xmin, _ymin, xmax, ymax = room.bbox(plan.block)
        return -(xmax + ymax)

    plan.start_room = min(plan.rooms, key=sw_distance).index
    plan.dock_room = min(plan.rooms, key=ne_distance).index
    start_c = plan.room_centre(plan.start_room)
    dock_c = plan.room_centre(plan.dock_room)
    heading = float(np.arctan2(dock_c[1] - start_c[1], dock_c[0] - start_c[0]))
    plan.start = (float(start_c[0]), float(start_c[1]), heading)
    plan.dock = (float(dock_c[0]), float(dock_c[1]), 0.0)
    return plan


def _difficulty(plan, specs, route_points):
    """Numbers that say *why* this house is hard, not adjectives."""
    route = np.asarray(route_points, dtype=float)
    crossings = 0
    for spec in specs:
        points = np.asarray(spec["waypoints"], dtype=float)
        for a, b in zip(points[:-1], points[1:]):
            for i in range(0, max(1, int(np.linalg.norm(b - a) / 0.2)) + 1):
                p = a + (b - a) * (i / max(1, int(np.linalg.norm(b - a) / 0.2)))
                if np.min(np.linalg.norm(route - p, axis=1)) < 0.7:
                    crossings += 1
                    break
    doors = [d.width for d in plan.doors]
    return {
        "rooms": len(plan.rooms),
        "doors": len(plan.doors),
        "targets": len(specs),
        "people": sum(1 for s in specs if s.get("kind") == "npc"),
        "objects": sum(1 for s in specs if s.get("kind") == "object"),
        "targets_per_m2": round(len(specs) / (plan.width * plan.height), 3),
        "targets_crossing_the_route": int(crossings),
        "narrowest_door_m": round(float(min(doors)) if doors else 0.0, 2),
        "mean_target_speed_mps": round(float(np.mean([s["speed"] for s in specs])), 2),
    }


def generate_gauntlet(seed: int = 3, npcs: int = 6, movers: int = 5):
    """A hard house: a maze of small rooms, many fast movers crossing one corridor."""
    # one doorway per open edge only: with a spanning-tree house every route funnels
    # through the same doors, which is what makes the encounter unavoidable rather
    # than a lottery
    plan = _force_corners(generate_floorplan(seed, cols=5, rows=4, max_room_blocks=1,
                                             door_policy="tree",
                                             extra_door_probability=0.0))
    rng = np.random.default_rng(seed * 7717 + 101)
    corridor = [plan.start_room] + _room_path(plan)
    route_points = np.asarray(plan.route_waypoints(corridor), dtype=float)
    # face along the route, not at the dock: a start heading that points the wrong
    # way makes the controller reverse out of the first doorway and reverse into a
    # wall, which is a start-state artefact rather than a hard scene
    if len(route_points) > 1:
        first = route_points[1] - route_points[0]
        last = route_points[-1] - route_points[-2]
        plan.start = (float(route_points[0][0]), float(route_points[0][1]),
                      float(np.arctan2(first[1], first[0])))
        plan.dock = (float(route_points[-1][0]), float(route_points[-1][1]),
                     float(np.arctan2(last[1], last[0])))
    route_length = float(np.sum(np.linalg.norm(np.diff(route_points, axis=0), axis=1)))
    eta = route_length / 0.45                 # about how long the robot takes

    specs = []
    behaviours = [str(b) for b in rng.choice(BEHAVIORS, size=min(npcs, len(BEHAVIORS)))]
    for i in range(npcs):
        behavior = behaviours[i % len(behaviours)]
        walk = _corridor_walk(plan, rng, corridor, behavior)
        waypoints = plan.route_waypoints(walk)
        spec = target(waypoints, speed=0.60, mode="pingpong",
                      delay=float(rng.uniform(0.0, eta)), name=f"{behavior}_{i}",
                      speeds=[float(rng.uniform(0.50, 0.75)) for _ in range(max(1, len(waypoints) - 1))],
                      jitter=0.02)
        spec["behavior"] = behavior
        spec["kind"] = "npc"
        specs.append(spec)
    for i, spec in enumerate(build_movers(plan, seed + 5, count=movers, radius=0.30)):
        spec["speed"] = float(min(0.60, spec["speed"] * 1.6))
        spec["delay"] = float(rng.uniform(0.0, eta))
        spec["name"] = f"mover_{i}"
        specs.append(spec)

    # nobody may be standing on the robot at t=0: a target that starts inside the
    # robot is a spawn artefact, not a hard scene
    start_xy = np.array(plan.start[:2], dtype=float)
    for spec in specs:
        probe = DynamicTarget(radius=spec.get("radius", 0.25),
                              waypoints=spec["waypoints"],
                              speed=spec.get("speed", 0.5),
                              mode=spec.get("mode", "pingpong"),
                              delay=spec.get("delay", 0.0),
                              name=spec.get("name", "target"),
                              speeds=spec.get("speeds"),
                              accel=spec.get("accel"),
                              pause=spec.get("pause", 0.0),
                              jitter=spec.get("jitter", 0.0))
        for t in (0.0, 0.5, 1.0):
            if np.linalg.norm(np.asarray(probe.state_at(t)["pos"]) - start_xy) < 1.0:
                spec["delay"] = float(spec.get("delay", 0.0)) + 4.0
                break

    routes = [np.asarray(spec["waypoints"], dtype=float) for spec in specs]
    place_furniture(plan, routes + [route_points], seed, density=0.30)
    return Gauntlet(plan=plan, specs=specs,
                    difficulty=_difficulty(plan, specs, route_points))


def _corridor_walk(plan, rng, corridor, behavior):
    """A walk that starts inside the robot's corridor, so the paths must cross."""
    room = int(corridor[int(rng.integers(0, len(corridor)))])
    length = {"loop_steady": 5, "loop_pausing": 3, "pingpong_steady": 2,
              "pingpong_pausing": 2, "stop_once": 3}.get(behavior, 3)
    walk = [room]
    for _ in range(length):
        options = plan.neighbours(room)
        if not options:
            break
        room = int(options[int(rng.integers(0, len(options)))][0])
        walk.append(room)
    return walk


def _room_path(plan):
    """Room-by-room route from the start to the dock (BFS over the room graph)."""
    start, goal = plan.start_room, plan.dock_room
    frontier = [start]
    came = {start: None}
    while frontier:
        nxt = []
        for room in frontier:
            if room == goal:
                path = [room]
                while came[path[-1]] is not None:
                    path.append(came[path[-1]])
                return path[::-1][1:]
            for other, _door in plan.neighbours(room):
                if other not in came:
                    came[other] = room
                    nxt.append(other)
        frontier = nxt
    return []
