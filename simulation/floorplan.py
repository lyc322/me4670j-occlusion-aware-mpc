"""Procedural floor plans: a roguelike house of connected rooms.

The project assumes a known static map, so the interesting question is not
*where am I* but *what lives here*.  This module generates a new house for every
seed - a grid of rooms with doorways punched through a spanning tree of the room
graph - and hands it to the existing stack as a normal
:class:`experiments.scenarios.Scenario`, so nothing about the planner, the MPC or
the tracker needs to know that the map was generated.

Geometry is deterministic per seed and always connected: the doorway set is a
spanning tree of the room grid plus a few extra openings, which makes loops
without ever isolating a room.

    plan = generate_floorplan(seed=3, cols=4, rows=3)
    scenario = plan.scenario("house_3", npcs)

The layout uses only axis-aligned rectangles (walls) and boxes (furniture),
because that is what ``simulation.world.Rect`` and the ray caster understand.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from experiments.scenarios import Scenario, target

WALL_THICKNESS = 0.10
FURNITURE_MARGIN = 0.35


@dataclass
class Door:
    x: float
    y: float
    normal: tuple[float, float]     # unit vector across the wall
    rooms: tuple[tuple[int, int], tuple[int, int]]


@dataclass
class FloorPlan:
    seed: int
    width: float
    height: float
    cols: int
    rows: int
    cell_rects: list[tuple[float, float, float, float]]   # inner free area per room
    walls: list[list[float]] = field(default_factory=list)
    furniture: list[list[float]] = field(default_factory=list)
    doors: list[Door] = field(default_factory=list)
    start: tuple[float, float, float] = (0.5, 0.5, 0.0)
    dock: tuple[float, float, float] = (9.0, 7.0, 0.0)
    start_room: tuple[int, int] = (0, 0)
    dock_room: tuple[int, int] = (0, 0)

    # -- queries ----------------------------------------------------------
    def room_centre(self, room):
        xmin, ymin, xmax, ymax = self.cell_rects[room[0] * self.cols + room[1]]
        return np.array([0.5 * (xmin + xmax), 0.5 * (ymin + ymax)])

    def room_half(self, room):
        xmin, ymin, xmax, ymax = self.cell_rects[room[0] * self.cols + room[1]]
        return np.array([0.5 * (xmax - xmin), 0.5 * (ymax - ymin)])

    def room_of(self, point):
        """Index of the room containing ``point`` (nearest room otherwise)."""
        best, best_d = (0, 0), np.inf
        for r in range(self.rows):
            for c in range(self.cols):
                xmin, ymin, xmax, ymax = self.cell_rects[r * self.cols + c]
                dx = max(xmin - point[0], 0.0, point[0] - xmax)
                dy = max(ymin - point[1], 0.0, point[1] - ymax)
                d = float(np.hypot(dx, dy))
                if d < best_d:
                    best, best_d = (r, c), d
        return best

    def door_between(self, room_a, room_b):
        for door in self.doors:
            if set(door.rooms) == {room_a, room_b}:
                return door
        return None

    def neighbours(self, room):
        out = []
        for door in self.doors:
            a, b = door.rooms
            if a == room:
                out.append((b, door))
            elif b == room:
                out.append((a, door))
        return out

    def route_waypoints(self, rooms, clearance: float = 0.35):
        """Polyline through ``rooms``: room centres joined through doorway points."""
        if not rooms:
            return []
        points = [self.room_centre(rooms[0])]
        for a, b in zip(rooms[:-1], rooms[1:]):
            door = self.door_between(a, b)
            if door is None:
                continue
            centre = np.array([door.x, door.y])
            normal = np.array(door.normal, dtype=float)
            points.append(centre - normal * clearance)
            points.append(centre + normal * clearance)
            points.append(self.room_centre(b))
        return [tuple(np.round(p, 4)) for p in points]

    def scenario(self, name: str, npcs=(), description: str = "") -> Scenario:
        return Scenario(
            name=name,
            description=description or f"procedural house, seed {self.seed}",
            start=tuple(self.start),
            dock=tuple(self.dock),
            walls=[list(w) for w in self.walls],
            furniture=[list(f) for f in self.furniture],
            targets=list(npcs),
            tags=("dynamic", "floorplan"),
        )


def _random_spanning_tree(cols, rows, rng):
    """Randomised Prim over the room grid; returns the set of open edges."""
    nodes = [(r, c) for r in range(rows) for c in range(cols)]
    start = nodes[int(rng.integers(0, len(nodes)))]
    inside = {start}
    edges = set()
    frontier = []
    for neighbour in _grid_neighbours(start, cols, rows):
        frontier.append((start, neighbour))
    while frontier:
        i = int(rng.integers(0, len(frontier)))
        a, b = frontier.pop(i)
        if b in inside:
            continue
        edges.add(frozenset((a, b)))
        inside.add(b)
        for neighbour in _grid_neighbours(b, cols, rows):
            if neighbour not in inside:
                frontier.append((b, neighbour))
    return edges


def _grid_neighbours(node, cols, rows):
    r, c = node
    out = []
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < rows and 0 <= cc < cols:
            out.append((rr, cc))
    return out


def generate_floorplan(seed: int, cols: int = 4, rows: int = 3,
                       width: float = 10.0, height: float = 8.0,
                       door_width: float = 1.0, margin: float = 0.30,
                       extra_door_probability: float = 0.30) -> FloorPlan:
    """A connected house of ``cols x rows`` rooms with a doorway per open edge."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(margin, width - margin, cols + 1)
    ys = np.linspace(margin, height - margin, rows + 1)
    plan = FloorPlan(seed=seed, width=width, height=height, cols=cols, rows=rows,
                     cell_rects=[])
    half = WALL_THICKNESS / 2.0

    # inner free rectangle of every room, inset by half a wall on each side
    for r in range(rows):
        for c in range(cols):
            plan.cell_rects.append((xs[c] + half, ys[r] + half,
                                    xs[c + 1] - half, ys[r + 1] - half))

    open_edges = set(_random_spanning_tree(cols, rows, rng))
    for edge in list(open_edges):
        pass
    # a few extra openings, so the house has loops, not just a tree
    for r in range(rows):
        for c in range(cols):
            for neighbour in _grid_neighbours((r, c), cols, rows):
                edge = frozenset(((r, c), neighbour))
                if edge in open_edges:
                    continue
                if rng.random() < extra_door_probability:
                    open_edges.add(edge)

    def carve_horizontal(r, c):
        """Wall between (r, c) and (r, c + 1): x = xs[c + 1]."""
        x = xs[c + 1]
        y_lo, y_hi = ys[r], ys[r + 1]
        edge = frozenset(((r, c), (r, c + 1)))
        if edge not in open_edges:
            plan.walls.append([x - half, y_lo, x + half, y_hi])
            return
        span_lo, span_hi = y_lo + 0.6 * door_width, y_hi - 0.6 * door_width
        door_y = float(rng.uniform(span_lo, span_hi))
        plan.walls.append([x - half, y_lo, x + half, door_y - door_width / 2.0])
        plan.walls.append([x - half, door_y + door_width / 2.0, x + half, y_hi])
        plan.doors.append(Door(x=x, y=door_y, normal=(1.0, 0.0),
                               rooms=((r, c), (r, c + 1))))

    def carve_vertical(r, c):
        """Wall between (r, c) and (r + 1, c): y = ys[r + 1]."""
        y = ys[r + 1]
        x_lo, x_hi = xs[c], xs[c + 1]
        edge = frozenset(((r, c), (r + 1, c)))
        if edge not in open_edges:
            plan.walls.append([x_lo, y - half, x_hi, y + half])
            return
        span_lo, span_hi = x_lo + 0.6 * door_width, x_hi - 0.6 * door_width
        door_x = float(rng.uniform(span_lo, span_hi))
        plan.walls.append([x_lo, y - half, door_x - door_width / 2.0, y + half])
        plan.walls.append([door_x + door_width / 2.0, y - half, x_hi, y + half])
        plan.doors.append(Door(x=door_x, y=y, normal=(0.0, 1.0),
                               rooms=((r, c), (r + 1, c))))

    for r in range(rows):
        for c in range(cols - 1):
            carve_horizontal(r, c)
    for r in range(rows - 1):
        for c in range(cols):
            carve_vertical(r, c)

    # Furniture is placed later, once the NPC routes are known: a box sitting on a
    # routine would make the generated scenario invalid, and avoiding the routes is
    # easier than regenerating the house.  See ``place_furniture``.

    # start and dock in two different rooms, both at room centres
    order = [(r, c) for r in range(rows) for c in range(cols)]
    rng.shuffle(order)
    plan.start_room, plan.dock_room = order[0], order[-1]
    start_c = plan.room_centre(plan.start_room)
    dock_c = plan.room_centre(plan.dock_room)
    heading = float(np.arctan2(dock_c[1] - start_c[1], dock_c[0] - start_c[0]))
    plan.start = (float(start_c[0]), float(start_c[1]), heading)
    plan.dock = (float(dock_c[0]), float(dock_c[1]), 0.0)
    return plan


def _touches_door(box, door, door_width, margin=0.25):
    xmin, ymin, xmax, ymax = box
    reach = door_width / 2.0 + margin
    return (xmin - reach <= door.x <= xmax + reach
            and ymin - reach <= door.y <= ymax + reach)


def _segment_box_distance(a, b, box):
    """Distance from segment a-b to an axis-aligned box (0 if it crosses)."""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    xmin, ymin, xmax, ymax = box
    best = np.inf
    for t in np.linspace(0.0, 1.0, 24):
        x = ax + t * (bx - ax)
        y = ay + t * (by - ay)
        dx = max(xmin - x, 0.0, x - xmax)
        dy = max(ymin - y, 0.0, y - ymax)
        best = min(best, float(np.hypot(dx, dy)))
    return best


def place_furniture(plan: FloorPlan, routes, seed: int, door_width: float = 1.0,
                    density: float = 0.45, clearance: float = 0.30):
    """Put a small box in a corner of some rooms, clear of doors and of routines.

    ``routes`` is a list of waypoint polylines (the NPC routines).  Furniture is
    rejected if it comes within ``clearance`` of any of them, which keeps the
    generated scenario valid without guessing.
    """
    rng = np.random.default_rng(seed * 104729 + 7)
    for r in range(plan.rows):
        for c in range(plan.cols):
            if rng.random() > density:
                continue
            xmin, ymin, xmax, ymax = plan.cell_rects[r * plan.cols + c]
            size = float(rng.uniform(0.45, 0.62))
            sx = 1 if rng.random() < 0.5 else -1
            sy = 1 if rng.random() < 0.5 else -1
            cx = (xmax - FURNITURE_MARGIN - size / 2) if sx > 0 \
                else (xmin + FURNITURE_MARGIN + size / 2)
            cy = (ymax - FURNITURE_MARGIN - size / 2) if sy > 0 \
                else (ymin + FURNITURE_MARGIN + size / 2)
            box = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]
            if any(_touches_door(box, door, door_width) for door in plan.doors):
                continue
            if any(_segment_box_distance(a, b, box) < clearance
                   for route in routes for a, b in zip(route[:-1], route[1:])):
                continue
            plan.furniture.append(box)
    return plan.furniture


# ---------------------------------------------------------------- NPC grammar
ARCHETYPES = ("commuter", "patroller", "wanderer", "loiterer")


def random_room_walk(plan, rng, length, loop=True):
    """A walk over the room graph that only uses existing doorway connections.

    Unvisited rooms are preferred, so a patrol actually crosses the house instead
    of orbiting two rooms; if the walk dead-ends in a cul-de-sac it backtracks.
    """
    room = (int(rng.integers(0, plan.rows)), int(rng.integers(0, plan.cols)))
    walk = [room]
    visited = {room}
    for _ in range(length):
        options = plan.neighbours(room)
        if not options:
            break
        fresh = [nxt for nxt, _ in options if nxt not in visited]
        pool = fresh if fresh else [nxt for nxt, _ in options]
        room = pool[int(rng.integers(0, len(pool)))]
        walk.append(room)
        visited.add(room)
    if loop and len(walk) > 2 and walk[-1] != walk[0]:
        walk.append(walk[0])
    return walk


def build_npcs(plan: FloorPlan, seed: int, count: int = 3):
    """NPC specs for one house: a mix of archetypes with different routines."""
    rng = np.random.default_rng(seed * 7919 + 13)
    specs = []
    chosen = [str(a) for a in rng.choice(ARCHETYPES, size=count, replace=False)]
    for i, archetype in enumerate(chosen):
        name = f"{archetype}_{i}"
        delay = float(rng.uniform(0.0, 3.0))
        if archetype == "commuter":
            walk = random_room_walk(plan, rng, length=1, loop=False)
            spec = target(plan.route_waypoints(walk), speed=0.55, mode="pingpong",
                          delay=delay, name=name, speeds=[0.55] * max(1, len(walk) - 1))
        elif archetype == "patroller":
            walk = random_room_walk(plan, rng, length=4, loop=True)
            spec = target(plan.route_waypoints(walk), speed=0.50, mode="loop",
                          delay=delay, name=name)
        elif archetype == "wanderer":
            walk = random_room_walk(plan, rng, length=6, loop=True)
            spec = target(plan.route_waypoints(walk), speed=0.65, mode="loop",
                          delay=delay, name=name, accel=0.5)
        else:                                     # loiterer
            walk = random_room_walk(plan, rng, length=2, loop=True)
            spec = target(plan.route_waypoints(walk), speed=0.40, mode="loop",
                          delay=delay, name=name, pause=float(rng.uniform(1.0, 2.0)))
        spec["archetype"] = archetype
        specs.append(spec)
    return specs


def floorplan_dataset(seeds, cols=4, rows=3, npcs=3, door_width=1.0,
                      place_boxes: bool = True):
    """(plan, specs, scenario) per seed, with waypoint validity checked."""
    out = []
    for seed in seeds:
        plan = generate_floorplan(int(seed), cols=cols, rows=rows, door_width=door_width)
        specs = build_npcs(plan, int(seed), count=npcs)
        if place_boxes:
            routes = [np.asarray(spec["waypoints"], dtype=float) for spec in specs]
            place_furniture(plan, routes, int(seed), door_width=door_width)
        scenario = plan.scenario(f"house_{seed}", npcs=specs)
        problems = scenario.validate()
        if problems:
            raise RuntimeError(f"generated house {seed} is invalid: {problems[:3]}")
        out.append((plan, specs, scenario))
    return out
