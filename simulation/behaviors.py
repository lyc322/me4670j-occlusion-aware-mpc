"""NPC and object behaviours, named after the simulator's own motion model.

``simulation/dynamic_obstacle.py`` already defines how a target moves: a ``mode``
of ``pingpong`` / ``loop`` / ``stop``, per-segment ``speeds``, an ``accel`` limit,
a ``pause`` at waypoints and a ``jitter``.  Rather than invent a parallel
vocabulary, the classes below are exactly those modes crossed with the parameter
regimes that change how predictable the motion is:

============================  =============================================
class                         what it is in the simulator's terms
============================  =============================================
``loop_steady``               ``mode="loop"``, one speed, no pause - a patrol
``loop_pausing``              ``mode="loop"`` with ``pause`` - stop-and-go
``pingpong_steady``           ``mode="pingpong"``, no pause - a commute
``pingpong_pausing``          ``mode="pingpong"`` with ``pause`` at each end
``stop_once``                 ``mode="stop"`` - walks once, then parks
============================  =============================================

So a learned classifier that names these classes is naming a *mode regime of the
existing simulator*, not a new ontology, and any one of them can be reproduced by
hand with the documented ``target(...)`` arguments.

Objects that move (a cart shuttling along a room, a sliding chair) are the same
mechanism with a larger radius and a short shuttle route; ``kind`` keeps them
separable from people in the metrics.
"""
from __future__ import annotations

import numpy as np

from experiments.scenarios import target

BEHAVIORS = ("loop_steady", "loop_pausing", "pingpong_steady",
             "pingpong_pausing", "stop_once")

# behaviour -> the simulator arguments that define it
BEHAVIOR_SPECS = {
    "loop_steady": dict(mode="loop", speeds=(0.55, 0.55), accel=None, pause=0.0,
                        jitter=0.02),
    "loop_pausing": dict(mode="loop", speeds=(0.45, 0.45), accel=None, pause=1.5,
                         jitter=0.02),
    "pingpong_steady": dict(mode="pingpong", speeds=(0.60,), accel=None, pause=0.0,
                            jitter=0.02),
    "pingpong_pausing": dict(mode="pingpong", speeds=(0.50,), accel=None, pause=2.0,
                             jitter=0.02),
    "stop_once": dict(mode="stop", speeds=(0.65, 0.65), accel=0.5, pause=0.0,
                      jitter=0.02),
}


def random_room_walk(plan, rng, length, loop=True):
    """A walk over the room graph, preferring rooms not yet visited.

    A loop is only closed when the last room actually shares a doorway with the
    first one; otherwise the closing edge would be a straight line through walls,
    which is exactly what ``Scenario.validate()`` rejects.  When no genuine cycle
    is available the walk is repaired: the tail is dropped back to the last room
    that *is* adjacent to the start.
    """
    room = int(rng.integers(0, len(plan.rooms)))
    walk = [room]
    visited = {room}
    for _ in range(length):
        options = plan.neighbours(room)
        if not options:
            break
        fresh = [nxt for nxt, _ in options if nxt not in visited]
        pool = fresh if fresh else [nxt for nxt, _ in options]
        room = int(pool[int(rng.integers(0, len(pool)))])
        walk.append(room)
        visited.add(room)
    if len(walk) < 2:
        return walk
    if not loop:
        return walk
    start = walk[0]
    adjacent = {nxt for nxt, _ in plan.neighbours(start)}
    for cut in range(len(walk) - 1, 0, -1):
        if walk[cut] in adjacent and walk[cut] != start:
            return walk[:cut + 1] + [start]
    return walk                                  # no cycle available: keep it open


def sample_behavior(plan, rng, behavior: str, name: str, delay: float,
                    walk_length: int | None = None, radius: float = 0.25):
    """One target dict for ``behavior``, routed through the house's doorways.

    The route is checked against the walls with the target's own radius before it
    is accepted, and a rejection re-draws the walk: a polyomino house has tight
    corners, and a route that clips a wall would poison the whole scenario.
    """
    if behavior not in BEHAVIOR_SPECS:
        raise KeyError(f"unknown behaviour {behavior!r}")
    args = dict(BEHAVIOR_SPECS[behavior])
    loop = args["mode"] != "stop"
    if walk_length is None:
        walk_length = {"loop_steady": 4, "loop_pausing": 2,
                       "pingpong_steady": 1, "pingpong_pausing": 1,
                       "stop_once": 2}[behavior]
    waypoints = None
    for _attempt in range(8):
        walk = random_room_walk(plan, rng, length=walk_length, loop=loop)
        candidate = plan.route_waypoints(walk)
        if len(candidate) >= 2 and _route_clear(plan, candidate, radius + 0.03):
            waypoints = candidate
            break
    if waypoints is None:                       # fallback: one doorway hop
        options = plan.neighbours(plan.start_room)
        walk = [plan.start_room] + ([options[0][0]] if options else [])
        waypoints = plan.route_waypoints(walk)
    if len(waypoints) < 2:
        waypoints = [tuple(plan.room_centre(plan.start_room)),
                     tuple(plan.room_centre(plan.dock_room))]
    speeds = args["speeds"]
    if len(speeds) > 1 and len(waypoints) - 1 != len(speeds):
        speeds = (float(np.mean(speeds)),) * max(1, len(waypoints) - 1)
    spec = target(waypoints, speed=float(np.mean(speeds)), mode=args["mode"],
                  delay=delay, name=name, speeds=list(speeds), accel=args["accel"],
                  pause=args["pause"], jitter=args["jitter"], radius=radius)
    spec["behavior"] = behavior
    spec["kind"] = "npc"
    return spec


def build_npcs(plan, seed: int, count: int = 3):
    """A mix of behaviour classes, one delay each, all routed in this house."""
    rng = np.random.default_rng(seed * 7919 + 13)
    behaviors = [str(b) for b in rng.choice(BEHAVIORS, size=count, replace=False)]
    specs = []
    for i, behavior in enumerate(behaviors):
        delay = float(rng.uniform(0.0, 4.0))
        specs.append(sample_behavior(plan, rng, behavior, f"{behavior}_{i}", delay))
    return specs


def _point_clear(plan, point, clearance: float) -> bool:
    x, y = float(point[0]), float(point[1])
    if not (clearance <= x <= plan.width - clearance
            and clearance <= y <= plan.height - clearance):
        return False
    for xmin, ymin, xmax, ymax in plan.walls:
        dx = max(xmin - x, 0.0, x - xmax)
        dy = max(ymin - y, 0.0, y - ymax)
        if np.hypot(dx, dy) < clearance:
            return False
    return True


def _route_clear(plan, waypoints, clearance: float) -> bool:
    """Every point of the polyline, sampled as the simulator does, is free."""
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        steps = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.02)))
        for i in range(steps + 1):
            point = a + (b - a) * (i / steps)
            if not _point_clear(plan, point, clearance):
                return False
    return True


def shuttle_waypoints(plan, rng, room_index: int, radius: float = 0.30):
    """Two points inside one room for an object that slides back and forth.

    The pair is checked against the walls with the object's own radius, because an
    object is fatter than a person: a shuttle that is fine for an NPC can clip a
    wall for a cart.
    """
    room = plan.rooms[room_index]
    centre = plan.block_centre(room.blocks[int(rng.integers(0, len(room.blocks)))])
    axis = np.array([1.0, 0.0]) if rng.random() < 0.5 else np.array([0.0, 1.0])
    need = radius + 0.12
    for half in (0.55, 0.40, 0.25):
        a = centre - axis * half
        b = centre + axis * half
        if _point_clear(plan, a, need) and _point_clear(plan, b, need):
            return [(round(float(a[0]), 4), round(float(a[1]), 4)),
                    (round(float(b[0]), 4), round(float(b[1]), 4))]
    # last resort: a very short slide that is always inside the block interior
    a = centre - axis * 0.15
    b = centre + axis * 0.15
    return [(round(float(a[0]), 4), round(float(a[1]), 4)),
            (round(float(b[0]), 4), round(float(b[1]), 4))]


def build_movers(plan, seed: int, count: int = 1, radius: float = 0.30):
    """Objects that move: short shuttles, slower than people, ping-pong only."""
    rng = np.random.default_rng(seed * 15485863 + 3)
    specs = []
    for i in range(count):
        room = int(rng.integers(0, len(plan.rooms)))
        waypoints = shuttle_waypoints(plan, rng, room, radius=radius)
        for _attempt in range(4):
            if _route_clear(plan, waypoints, radius + 0.03):
                break
            room = int(rng.integers(0, len(plan.rooms)))
            waypoints = shuttle_waypoints(plan, rng, room, radius=radius)
        speed = float(rng.uniform(0.15, 0.30))
        spec = target(waypoints, speed=speed, mode="pingpong",
                      delay=float(rng.uniform(0.0, 5.0)), name=f"mover_{i}",
                      radius=radius, speeds=[speed], jitter=0.01)
        spec["behavior"] = "object_shuttle"
        spec["kind"] = "object"
        specs.append(spec)
    return specs


def build_population(plan, seed: int, npcs: int = 3, movers: int = 1):
    """People plus moving objects for one house."""
    return build_npcs(plan, seed, count=npcs) + build_movers(plan, seed, count=movers)
