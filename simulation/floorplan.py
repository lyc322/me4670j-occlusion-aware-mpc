"""Procedural houses made of tetromino-like rooms.

The map is covered by a grid of blocks (2 x 2 m by default, 5 x 4 = 20 of them).
Blocks are then merged into rooms of one, two or three blocks, which gives the
shapes a Tetris board has: single blocks are squares, two blocks are dominoes, and
three blocks make L, T or straight rooms.  Every room is therefore a polyomino,
and a house contains rooms of several sizes and shapes.

Two consequences that matter downstream:

* walls are derived from the block partition, so a long wall between two rooms is
  several collinear segments; doorways are carved from those segments;
* a path through an L-shaped room cannot be a straight line, so routines are routed
  **block by block** (BFS inside the room).  A polyline that cut a corner would
  leave the room, and ``Scenario.validate()`` would reject it.

The public surface is what ``simulation.multilevel`` and the experiments use:
``plan.rooms``, ``plan.walls``, ``plan.furniture``, ``plan.doors``,
``plan.room_centre``, ``plan.room_of``, ``plan.neighbours``,
``plan.route_waypoints`` and ``plan.scenario``.

Behaviour lives in ``simulation.behaviors``: this module only knows geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from experiments.scenarios import Scenario

MAX_ROOM_BLOCKS = 3          # a room is 1-3 blocks: square, domino, or L/T
WALL_THICKNESS = 0.10
FURNITURE_MARGIN = 0.25

NEIGHBOURS_4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class Room:
    index: int
    blocks: list[tuple[int, int]]          # block grid coordinates (bx, by)

    def bbox(self, block: float) -> tuple[float, float, float, float]:
        xs = [b[0] for b in self.blocks]
        ys = [b[1] for b in self.blocks]
        return (min(xs) * block, min(ys) * block,
                (max(xs) + 1) * block, (max(ys) + 1) * block)

    def area(self, block: float) -> float:
        return len(self.blocks) * block * block

    @property
    def shape(self) -> str:
        n = len(self.blocks)
        if n == 1:
            return "square"
        if n == 2:
            return "domino"
        return "L" if _corners(self.blocks) else "straight"


def _corners(blocks):
    """Blocks with exactly two orthogonal neighbours inside the set (L corners)."""
    have = set(blocks)
    out = []
    for bx, by in blocks:
        n = sum(((bx + dx, by + dy) in have) for dx, dy in NEIGHBOURS_4)
        if n == 2:
            out.append((bx, by))
    return out


@dataclass
class Door:
    x: float
    y: float
    normal: tuple[float, float]            # across the wall
    rooms: tuple[int, int]
    width: float = 1.0


@dataclass
class FloorPlan:
    seed: int
    width: float
    height: float
    cols: int
    rows: int
    block: float = 2.0
    rooms: list[Room] = field(default_factory=list)
    walls: list[list[float]] = field(default_factory=list)
    furniture: list[list[float]] = field(default_factory=list)
    doors: list[Door] = field(default_factory=list)
    start: tuple[float, float, float] = (0.5, 0.5, 0.0)
    dock: tuple[float, float, float] = (9.0, 7.0, 0.0)
    start_room: int = 0
    dock_room: int = 1

    # -- room queries -----------------------------------------------------
    def block_rect(self, block) -> tuple[float, float, float, float]:
        bx, by = block
        half = WALL_THICKNESS / 2.0
        return (bx * self.block + half, by * self.block + half,
                (bx + 1) * self.block - half, (by + 1) * self.block - half)

    def block_centre(self, block) -> np.ndarray:
        bx, by = block
        return np.array([(bx + 0.5) * self.block, (by + 0.5) * self.block])

    def room_centre(self, room_index: int) -> np.ndarray:
        room = self.rooms[room_index]
        return np.mean([self.block_centre(b) for b in room.blocks], axis=0)

    def room_half(self, room_index: int) -> np.ndarray:
        xmin, ymin, xmax, ymax = self.rooms[room_index].bbox(self.block)
        return np.array([0.5 * (xmax - xmin), 0.5 * (ymax - ymin)])

    def room_of(self, point) -> int:
        """Room containing ``point``; the nearest room if it lands on a wall."""
        bx = int(np.clip(point[0] // self.block, 0, self.cols - 1))
        by = int(np.clip(point[1] // self.block, 0, self.rows - 1))
        for room in self.rooms:
            if (bx, by) in room.blocks:
                return room.index
        best, best_d = 0, np.inf
        for room in self.rooms:
            d = float(np.linalg.norm(self.room_centre(room.index) - point))
            if d < best_d:
                best, best_d = room.index, d
        return best

    def main_block(self, room_index: int) -> tuple[int, int]:
        return self.rooms[room_index].blocks[0]

    def neighbours(self, room_index: int):
        out = []
        for door in self.doors:
            a, b = door.rooms
            if a == room_index:
                out.append((b, door))
            elif b == room_index:
                out.append((a, door))
        return out

    def door_between(self, room_a: int, room_b: int):
        for door in self.doors:
            if set(door.rooms) == {room_a, room_b}:
                return door
        return None

    def block_path(self, room_index: int, start, goal):
        """BFS inside one room, so the polyline never leaves the polyomino."""
        blocks = set(self.rooms[room_index].blocks)
        if start not in blocks:
            start = min(blocks, key=lambda b: np.linalg.norm(
                self.block_centre(b) - self.block_centre(start)))
        if goal not in blocks:
            goal = min(blocks, key=lambda b: np.linalg.norm(
                self.block_centre(b) - self.block_centre(goal)))
        frontier = [start]
        came = {start: None}
        while frontier:
            nxt = []
            for cur in frontier:
                if cur == goal:
                    path = [cur]
                    while came[path[-1]] is not None:
                        path.append(came[path[-1]])
                    return path[::-1]
                for dx, dy in NEIGHBOURS_4:
                    cand = (cur[0] + dx, cur[1] + dy)
                    if cand in blocks and cand not in came:
                        came[cand] = cur
                        nxt.append(cand)
            frontier = nxt
        return [goal]

    def door_block(self, room_index: int, door: Door):
        """The block of ``room_index`` that touches ``door``."""
        room = self.rooms[room_index]
        near = np.array([door.x, door.y])
        candidates = []
        for block in room.blocks:
            xmin, ymin, xmax, ymax = self.block_rect(block)
            if xmin - 0.3 <= door.x <= xmax + 0.3 and ymin - 0.3 <= door.y <= ymax + 0.3:
                candidates.append(block)
        if candidates:
            return candidates[0]
        return min(room.blocks, key=lambda b: np.linalg.norm(self.block_centre(b) - near))

    # -- routines ---------------------------------------------------------
    def route_waypoints(self, room_path, door_clearance: float = 0.42):
        """Polyline through ``room_path``: inside rooms, out through doorways."""
        if not room_path:
            return []
        points = [self.block_centre(self.main_block(room_path[0]))]
        current_block = self.main_block(room_path[0])
        for a, b in zip(room_path[:-1], room_path[1:]):
            door = self.door_between(a, b)
            if door is None:
                # no doorway between these rooms: go through the two centres so the
                # polyline never jumps across a wall
                for room_index in (a, b):
                    point = self.room_centre(room_index)
                    if not np.allclose(point, points[-1]):
                        points.append(point)
                current_block = self.main_block(b)
                continue
            for block in self.block_path(a, current_block, self.door_block(a, door)):
                point = self.block_centre(block)
                if not np.allclose(point, points[-1]):
                    points.append(point)
            centre = np.array([door.x, door.y])
            normal = np.array(door.normal, dtype=float)
            points.append(centre - normal * door_clearance)
            points.append(centre + normal * door_clearance)
            current_block = self.door_block(b, door)
        for block in self.block_path(room_path[-1], current_block,
                                     self.main_block(room_path[-1])):
            point = self.block_centre(block)
            if not np.allclose(point, points[-1]):
                points.append(point)
        return [tuple(np.round(p, 4)) for p in points]

    def scenario(self, name: str, npcs=(), description: str = "", tags=()) -> Scenario:
        return Scenario(
            name=name,
            description=description or f"procedural polyomino house, seed {self.seed}",
            start=tuple(self.start),
            dock=tuple(self.dock),
            walls=[list(w) for w in self.walls],
            furniture=[list(f) for f in self.furniture],
            targets=list(npcs),
            tags=tuple(tags) or ("dynamic", "floorplan"),
        )

    # -- kept for callers that used the grid generator ---------------------
    @property
    def cell_rects(self):
        return [self.block_rect((bx, by))
                for by in range(self.rows) for bx in range(self.cols)]


# ------------------------------------------------------------------ building
def _merge_blocks(cols, rows, rng, max_room_blocks=3, weights=(1, 2, 2, 3)):
    """Partition the block grid into connected polyominoes of 1-3 blocks."""
    blocks = [(bx, by) for by in range(rows) for bx in range(cols)]
    rng.shuffle(blocks)
    unassigned = set(blocks)
    clusters = []
    for block in blocks:
        if block not in unassigned:
            continue
        target = int(rng.choice(weights))
        cluster = {block}
        unassigned.discard(block)
        while len(cluster) < min(target, max_room_blocks):
            frontier = []
            for bx, by in cluster:
                for dx, dy in NEIGHBOURS_4:
                    cand = (bx + dx, by + dy)
                    if cand in unassigned:
                        frontier.append(cand)
            if not frontier:
                break
            pick = frontier[int(rng.integers(0, len(frontier)))]
            cluster.add(pick)
            unassigned.discard(pick)
        clusters.append(sorted(cluster))
    return clusters


def _room_at(rooms, block):
    for room in rooms:
        if block in room.blocks:
            return room.index
    return -1


def _wall_segments(plan: FloorPlan):
    """Walls on every block edge whose two sides belong to different rooms."""
    half = WALL_THICKNESS / 2.0
    ids = {(bx, by): _room_at(plan.rooms, (bx, by))
           for by in range(plan.rows) for bx in range(plan.cols)}
    segments = []          # (x0, y0, x1, y1, room_a, room_b, orientation)
    for by in range(plan.rows):
        for bx in range(plan.cols):
            here = ids[(bx, by)]
            for dx, dy in ((1, 0), (0, 1)):
                other = (bx + dx, by + dy)
                if other not in ids:
                    continue
                there = ids[other]
                if there == here:
                    continue
                if dx:                     # vertical wall at x = (bx + 1) * block
                    x = (bx + 1) * plan.block
                    segments.append((x - half, by * plan.block, x + half,
                                     (by + 1) * plan.block, here, there, "v"))
                else:                      # horizontal wall at y = (by + 1) * block
                    y = (by + 1) * plan.block
                    segments.append((bx * plan.block, y - half,
                                     (bx + 1) * plan.block, y + half, here, there, "h"))
    return segments


def _adjacent_pairs(segments):
    pairs = set()
    for _x0, _y0, _x1, _y1, a, b, _o in segments:
        pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def _pick_door(plan, segments, room_a, room_b, rng, door_width):
    """A doorway on the boundary between two rooms, away from its corners."""
    options = [s for s in segments if {s[4], s[5]} == {room_a, room_b}]
    if not options:
        return None
    seg = options[int(rng.integers(0, len(options)))]
    x0, y0, x1, y1, _a, _b, orientation = seg
    if orientation == "v":
        lo, hi = y0, y1
        if hi - lo < door_width + 0.4:
            return None
        centre = float(rng.uniform(lo + door_width / 2 + 0.2,
                                   hi - door_width / 2 - 0.2))
        return Door(x=0.5 * (x0 + x1), y=centre, normal=(1.0, 0.0),
                    rooms=(room_a, room_b), width=door_width)
    lo, hi = x0, x1
    if hi - lo < door_width + 0.4:
        return None
    centre = float(rng.uniform(lo + door_width / 2 + 0.2,
                               hi - door_width / 2 - 0.2))
    return Door(x=centre, y=0.5 * (y0 + y1), normal=(0.0, 1.0),
                rooms=(room_a, room_b), width=door_width)


def _carve(plan: FloorPlan, segments, door_width):
    """Turn wall segments into rectangles, leaving door gaps."""
    rects = []
    for x0, y0, x1, y1, a, b, orientation in segments:
        hole = None
        for door in plan.doors:
            if set(door.rooms) != {a, b}:
                continue
            if orientation == "v" and abs(0.5 * (x0 + x1) - door.x) < 1e-6:
                hole = (door.y - door.width / 2, door.y + door.width / 2, "v")
            if orientation == "h" and abs(0.5 * (y0 + y1) - door.y) < 1e-6:
                hole = (door.x - door.width / 2, door.x + door.width / 2, "h")
        if hole is None:
            rects.append([x0, y0, x1, y1])
            continue
        lo, hi, kind = hole
        if kind == "v":
            if lo > y0:
                rects.append([x0, y0, x1, lo])
            if hi < y1:
                rects.append([x0, hi, x1, y1])
        else:
            if lo > x0:
                rects.append([x0, y0, lo, y1])
            if hi < x1:
                rects.append([hi, y0, x1, y1])
    return [r for r in rects if r[2] - r[0] > 1e-6 and r[3] - r[1] > 1e-6]


def _keep_connected(plan, pairs, doors, segments, rng, door_width):
    """Add doorways until every room is reachable."""
    have = {frozenset(d.rooms) for d in doors}
    graph = {room.index: set() for room in plan.rooms}
    for edge in have:
        a, b = tuple(edge)
        graph[a].add(b)
        graph[b].add(a)
    seen = {plan.rooms[0].index} if plan.rooms else set()
    stack = list(seen)
    while stack:
        node = stack.pop()
        for nxt in graph[node]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    for room in plan.rooms:
        if room.index in seen:
            continue
        for a, b in pairs:
            if room.index in (a, b) and frozenset((a, b)) not in have:
                door = _pick_door(plan, segments, a, b, rng, door_width)
                if door is not None:
                    doors.append(door)
                    have.add(frozenset((a, b)))
                    graph[a].add(b)
                    graph[b].add(a)
                    seen.add(room.index)
                    break
    return doors


def _spanning_tree_edges(plan, pairs, rng):
    """A randomised spanning tree over the room graph (a maze, not a hall)."""
    graph = {room.index: [] for room in plan.rooms}
    for a, b in pairs:
        graph[a].append(b)
        graph[b].append(a)
    start = plan.rooms[0].index
    seen = {start}
    tree = set()
    stack = [start]
    while stack:
        node = stack[-1]
        options = [nxt for nxt in graph[node] if nxt not in seen]
        if not options:
            stack.pop()
            continue
        nxt = int(options[int(rng.integers(0, len(options)))])
        seen.add(nxt)
        tree.add((min(node, nxt), max(node, nxt)))
        stack.append(nxt)
    return tree


def generate_floorplan(seed: int, cols: int = 5, rows: int = 4, width: float = 10.0,
                       height: float = 8.0, door_width: float = 1.0,
                       extra_door_probability: float = 0.35,
                       door_policy: str = "all",
                       max_room_blocks: int = MAX_ROOM_BLOCKS) -> FloorPlan:
    """A house of polyomino rooms, connected by doorways."""
    rng = np.random.default_rng(seed)
    plan = FloorPlan(seed=int(seed), width=width, height=height, cols=cols, rows=rows,
                     block=min(width / cols, height / rows))

    plan.rooms = [Room(index=i, blocks=list(blocks))
                  for i, blocks in enumerate(
                      _merge_blocks(cols, rows, rng, max_room_blocks=max_room_blocks))]
    segments = _wall_segments(plan)
    pairs = _adjacent_pairs(segments)
    if door_policy == "tree":
        # keep only a spanning tree of the room graph, so every route funnels
        # through the same doorways
        tree = _spanning_tree_edges(plan, pairs, rng)
        pairs = [(a, b) for (a, b) in pairs
                 if (a, b) in tree or rng.random() < extra_door_probability]
        extra_door_probability = 0.0
    for a, b in pairs:
        door = _pick_door(plan, segments, a, b, rng, door_width)
        if door is not None:
            plan.doors.append(door)
            if rng.random() < extra_door_probability:
                second = _pick_door(plan, segments, a, b, rng, door_width)
                if second is not None and all(
                        np.hypot(d.x - second.x, d.y - second.y) > 2.0 * door_width
                        for d in plan.doors):
                    plan.doors.append(second)
    plan.doors = _keep_connected(plan, pairs, plan.doors, segments, rng, door_width)
    plan.walls = _carve(plan, segments, door_width)

    order = list(range(len(plan.rooms)))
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
                    density: float = 0.55, clearance: float = 0.30):
    """Obstacles inside rooms, kept off doorways and off every routine."""
    rng = np.random.default_rng(seed * 104729 + 7)
    for room in plan.rooms:
        for block in room.blocks:
            if rng.random() > density:
                continue
            xmin, ymin, xmax, ymax = plan.block_rect(block)
            if xmax - xmin < 1.2 or ymax - ymin < 1.2:
                continue
            size = float(rng.uniform(0.45, 0.65))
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
