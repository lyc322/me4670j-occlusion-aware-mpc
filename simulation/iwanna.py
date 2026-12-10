"""I-wanna-style traps: obstacles that fire when the robot arrives.

An ordinary moving target runs on its own clock, so a robot can be lucky and pass
before it. These do not: every barrier is timed from the robot's *own* estimated
arrival at its position along the route, so waiting for a gap does not help - the
barrier is where the robot is. That is the mechanism behind the "I Wanna Be The
Guy" kind of cruelty: the level punishes the move you were obviously going to make.

The house is a hand-built serpentine corridor (1.6 m wide, three runs joined at
alternating ends) rather than a generated room grid. The reason is geometric: a
circle target has to keep its own radius clear of walls, so a barrier can only span
a passage narrow enough for that. In 2 m rooms no legal barrier blocks the way; in a
1.6 m corridor a radius-0.28 block leaves three centimetres at each side.

Trap kinds, all built on the simulator's existing motion modes:

``sweeper``      a block oscillating across the corridor at 1.2 m/s
``sliding_wall`` a large slow block that parks across the corridor
``crusher``      a block closing towards the arrival point and back
``late_gate``    a block that arrives after the robot committed, cutting the retreat

A one-shot crossing was not enough: methods A and B cruise above the assumed speed,
arrive early and slide through before the trigger. Every barrier therefore sweeps a
window that opens before the fastest plausible arrival.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.scenarios import Scenario, target

WIDTH, HEIGHT = 10.0, 8.0
CORRIDOR = 1.6
HALF = CORRIDOR / 2.0
RUNS = (1.5, 4.0, 6.5)


@dataclass
class Trap:
    name: str
    kind: str
    xy: tuple[float, float]
    fires_at_s: float
    radius: float


def _serpentine_walls():
    """Walls bounding three runs, joined at alternating ends."""
    lo, hi = 0.7, 9.3
    walls = [
        [0.4, 0.4, 9.6, 0.7],                 # below the first run
        [0.4, 7.3, 9.6, 7.6],                 # above the third run
        [0.4, 0.7, 0.7, 2.3],                 # left end of run 1
        [9.3, 0.7, 9.6, 2.3],                 # right end of run 1
        [0.4, 2.3, 8.5, 3.2],                 # band 1, open on the right
        [9.3, 2.3, 9.6, 3.2],
        [0.4, 3.2, 0.7, 4.8],                 # left end of run 2
        [9.3, 3.2, 9.6, 4.8],                 # right end of run 2
        [0.4, 4.8, 0.7, 5.7],                 # band 2, open on the left
        [1.5, 4.8, 9.3, 5.7],
        [0.4, 5.7, 0.7, 7.3],                 # left end of run 3
        [9.3, 5.7, 9.6, 7.3],                 # right end of run 3
    ]
    return walls


class SerpentinePlan:
    """The corridor, exposing what the demo and the scenario need."""

    def __init__(self):
        self.width, self.height = WIDTH, HEIGHT
        self.rooms, self.doors, self.furniture = [], [], []
        self.walls = _serpentine_walls()
        self.centreline = [(1.0, RUNS[0]), (8.9, RUNS[0]), (8.9, RUNS[1]),
                           (1.1, RUNS[1]), (1.1, RUNS[2]), (8.9, RUNS[2])]
        self.start = (self.centreline[0][0], self.centreline[0][1], 0.0)
        self.dock = (self.centreline[-1][0], self.centreline[-1][1], 0.0)

    def route_waypoints(self, _rooms=None):
        return [tuple(np.round(p, 4)) for p in self.centreline]

    def scenario(self, name: str = "iwanna", npcs=(), description: str = "",
                 tags=()):
        return Scenario(
            name=name,
            description=description or "serpentine corridor with arrival-timed traps",
            start=tuple(self.start), dock=tuple(self.dock),
            walls=[list(w) for w in self.walls],
            furniture=[],
            targets=list(npcs),
            tags=tuple(tags) or ("dynamic", "iwanna"),
        )


@dataclass
class IwannaScene:
    plan: SerpentinePlan
    specs: list
    traps: list
    route_length: float

    def scenario(self, name: str = "iwanna"):
        return self.plan.scenario(name, npcs=self.specs,
                                  description="serpentine corridor, traps timed to arrival",
                                  tags=("dynamic", "iwanna"))


def build_iwanna(seed: int = 11, traps: int = 5, cruise: float = 0.6):
    """Serpentine corridor with barriers timed to the robot's own arrival."""
    plan = SerpentinePlan()
    waypoints = np.asarray(plan.centreline, dtype=float)
    segment = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segment)])
    total = float(arc[-1])
    rng = np.random.default_rng(seed * 4241 + 17)

    candidates = np.linspace(1.2, max(1.4, total - 1.2), traps * 3)
    chosen = []
    for s in candidates[rng.permutation(len(candidates))]:
        if all(abs(s - other) > 1.1 for other in chosen):
            chosen.append(float(s))
        if len(chosen) >= traps:
            break

    specs, trap_list = [], []
    for index, s in enumerate(sorted(chosen)):
        i = int(np.clip(np.searchsorted(arc, s), 1, len(waypoints) - 1))
        fraction = (s - arc[i - 1]) / max(arc[i] - arc[i - 1], 1e-6)
        point = waypoints[i - 1] + (waypoints[i] - waypoints[i - 1]) * fraction
        direction = waypoints[i] - waypoints[i - 1]
        normal = np.array([-direction[1], direction[0]], dtype=float)
        normal /= max(np.linalg.norm(normal), 1e-6)
        eta = s / cruise
        kind = ("sweeper", "sliding_wall", "crusher", "late_gate")[index % 4]
        name = f"trap_{index}_{kind}"

        def ends(radius: float):
            reach = HALF - (radius + 0.04)
            if reach <= 0.1:
                return None
            return point - normal * reach, point + normal * reach

        if kind == "sweeper":
            arm = ends(0.32)
            if arm is None:
                continue
            spec = target([tuple(arm[0]), tuple(arm[1])], speed=1.20, mode="pingpong",
                          delay=max(0.0, eta - 2.5), name=name, radius=0.32,
                          speeds=[1.20], pause=0.0)
            trap_list.append(Trap(name, kind, tuple(point), round(eta, 2), 0.32))
        elif kind == "sliding_wall":
            arm = ends(0.40)
            if arm is None:
                continue
            spec = target([tuple(arm[0]), tuple(point)], speed=0.90, mode="stop",
                          delay=max(0.0, eta - 1.2), name=name, radius=0.40,
                          speeds=[0.90])
            trap_list.append(Trap(name, kind, tuple(point), round(eta, 2), 0.40))
        elif kind == "crusher":
            arm = ends(0.28)
            if arm is None:
                continue
            inner = point - normal * (HALF - 0.28) * 0.45
            spec = target([tuple(arm[0]), tuple(inner)], speed=0.90, mode="pingpong",
                          delay=max(0.0, eta - 2.0), name=name, radius=0.28,
                          speeds=[0.90], pause=0.2)
            trap_list.append(Trap(name, kind, tuple(point), round(eta, 2), 0.28))
        else:                                   # late_gate: cuts the retreat
            behind = waypoints[max(0, i - 1)]
            reach = HALF - (0.32 + 0.04)
            a = behind - normal * reach
            b = behind + normal * reach
            spec = target([tuple(a), tuple(b)], speed=1.10, mode="stop",
                          delay=max(0.0, eta + 0.3), name=name, radius=0.32,
                          speeds=[1.10])
            trap_list.append(Trap(name, kind, tuple(behind), round(eta + 0.3, 2), 0.32))
        spec["behavior"] = kind
        spec["kind"] = "trap"
        specs.append(spec)

    return IwannaScene(plan=plan, specs=specs, traps=trap_list,
                       route_length=round(total, 2))
