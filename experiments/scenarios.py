"""Experiment scenarios (guide section 06 / Phase 6).

A scenario is everything that is *not* the controller: the static map, the start pose,
the dock pose and the motion schedule of the dynamic targets. All three methods run the
same scenario with the same seed and phase, so any difference in the metrics is caused
by the controller.

Three static maps are used:

``default``  the 10 x 8 m map from the guide: wall_1 (upper half) and wall_2 (lower
             half) force an S-shaped route, so the robot passes two wall tips closely.
``clutter``  ``default`` plus one extra box in the diagonal aisle (static avoidance).
``corner``   an L-shaped corridor: a single wall with a free end, so the robot has to
             round the corner into a room it cannot see into. This is the textbook
             blind corner and the main occlusion test bed.

Dynamic target schedules are identical for every method, apart from the phase offset
used by the benchmark to sample different encounters of the same scene.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

DEFAULT_WALLS = [[3.9, 3.2, 4.3, 8.0], [6.8, 0.0, 7.2, 4.2]]
DEFAULT_FURNITURE = [[0.7, 6.0, 2.7, 7.2]]
# ------------------------------------------------------------------ unseen maps
# These two geometries are NOT used for tuning: they are the independent test set
# (``Robotics_MPC_Next_Steps.md`` P1/P5).  Both are on the same 10 x 8 m map.
PILLAR_WALLS = [[4.0, 3.0, 4.6, 5.0]]          # 0.6 x 2.0 m pillar, no walls
PILLAR_FURNITURE = []
DOOR_WALLS = [[3.0, 0.0, 3.4, 3.2], [3.0, 4.8, 3.4, 8.0]]   # 1.6 m doorway at y 3.2-4.8
DOOR_FURNITURE = [[7.2, 6.0, 8.4, 7.2]]
# held-out geometry: a T junction (the robot must round a wall end) and a 2.3 m corridor
TJUNC_WALLS = [[4.6, 2.4, 8.0, 2.8]]
TJUNC_FURNITURE = []
CORRIDOR_WALLS = [[0.0, 2.0, 6.8, 2.1], [0.0, 4.4, 6.8, 4.5]]
CORRIDOR_FURNITURE = []

CORNER_WALLS = [[0.0, 2.94, 6.6, 3.06]]
CORNER_FURNITURE = [[0.7, 6.4, 2.6, 7.4]]


@dataclass
class Scenario:
    name: str
    description: str
    start: tuple = (0.5, 0.5, 0.0)
    dock: tuple = (8.5, 5.5, 0.0)
    walls: list = field(default_factory=lambda: [list(w) for w in DEFAULT_WALLS])
    furniture: list = field(default_factory=lambda: [list(f) for f in DEFAULT_FURNITURE])
    targets: list = field(default_factory=list)
    tags: tuple = ()
    max_steps: int = 900
    width: float = 10.0
    height: float = 8.0

    # ------------------------------------------------------------------ config
    def map_overrides(self) -> dict:
        return {"width": self.width, "height": self.height,
                "walls": [list(w) for w in self.walls],
                "furniture": [list(f) for f in self.furniture],
                "dock": list(self.dock), "start": list(self.start)}

    def config(self, overrides: dict | None = None) -> dict:
        from configs import configs
        merged = {"map": self.map_overrides()}
        for section, values in (overrides or {}).items():
            merged.setdefault(section, {}).update(values)
        return configs(merged)

    def with_phase(self, phase: float) -> "Scenario":
        """Shift every target schedule by ``phase`` seconds (Monte-Carlo over encounters)."""
        if not self.targets:
            return self
        shifted = []
        for spec in self.targets:
            copy = dict(spec)
            copy["delay"] = float(spec.get("delay", 0.0)) + float(phase)
            shifted.append(copy)
        clone = Scenario(**{**self.__dict__, "targets": shifted})
        clone.phase_used = float(phase)
        clone.instance = -1
        clone.speed_scale = 1.0
        return clone

    def with_instance(self, index: int = 0, base_seed: int = 0) -> "Scenario":
        """A deterministic random instance of this scenario.

        The randomisation follows the protocol of ``Robotics_MPC_Next_Steps.md``
        (P1): the encounter phase is drawn uniformly from the original 0-6 s window
        and the target speed profile is scaled by a per-instance factor, so a run is
        not tied to one hand-picked timing.  Everything else (map, waypoints, sensor,
        robot) stays fixed, and the *same* instance is used for every method, which is
        what makes the paired comparison valid.

        The draw is a pure function of ``(scenario name, base_seed, index)`` so the
        whole experiment is reproducible from the CSV/JSON alone.
        """
        if not self.targets:
            return self
        seed = (zlib.crc32(self.name.encode("utf-8")) + 1000 * int(base_seed)
                + int(index)) % (2 ** 32)
        rng = np.random.default_rng(seed)
        phase = float(rng.uniform(0.0, 6.0))
        scale = float(rng.uniform(0.85, 1.15))
        specs = []
        for spec in self.targets:
            copy = dict(spec)
            copy["delay"] = float(spec.get("delay", 0.0)) + phase
            if "speeds" in copy:
                copy["speeds"] = [float(v) * scale for v in copy["speeds"]]
            copy["speed"] = float(copy.get("speed", 0.5)) * scale
            specs.append(copy)
        clone = Scenario(**{**self.__dict__, "targets": specs})
        clone.phase_used = phase
        clone.instance = int(index)
        clone.speed_scale = scale
        return clone

    # -------------------------------------------------------------- validation
    def validate(self, target_radius: float = 0.25, tol: float = 0.005) -> list[str]:
        """Check that every target waypoint polyline stays clear of the static map."""
        problems = []
        rects = [tuple(w) for w in self.walls] + [tuple(f) for f in self.furniture]
        for i, spec in enumerate(self.targets):
            pts = np.asarray(spec["waypoints"], dtype=float)
            r = float(spec.get("radius", target_radius)) + float(spec.get("jitter", 0.0))
            for a, b in zip(pts[:-1], pts[1:]):
                steps = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.02)))
                for t in np.linspace(0.0, 1.0, steps + 1):
                    p = a + t * (b - a)
                    if not (r < p[0] < self.width - r and r < p[1] < self.height - r):
                        problems.append(f"target {i} at {np.round(p, 2)} out of bounds")
                        break
                    for (xmin, ymin, xmax, ymax) in rects:
                        dx = max(xmin - p[0], 0.0, p[0] - xmax)
                        dy = max(ymin - p[1], 0.0, p[1] - ymax)
                        if np.hypot(dx, dy) < r + tol:
                            problems.append(
                                f"target {i} at {np.round(p, 2)} too close to "
                                f"rect {(xmin, ymin, xmax, ymax)}")
                            break
        return problems


def target(waypoints, speed: float = 0.5, mode: str = "pingpong",
           delay: float = 0.0, name: str = "target", radius: float | None = None,
           speeds=None, accel: float | None = None, pause: float = 0.0,
           jitter: float = 0.0, jitter_freq: float = 0.4) -> dict:
    """Target spec.

    ``speeds`` gives one cruise speed per polyline segment (``speed`` is the fallback),
    ``accel`` enables a trapezoidal acceleration profile, ``pause`` stops the target at
    every waypoint, and ``jitter`` adds a lateral sway of that amplitude in metres.
    """
    spec = {"waypoints": [list(map(float, w)) for w in waypoints],
            "speed": float(speed), "mode": mode, "delay": float(delay), "name": name}
    if radius is not None:
        spec["radius"] = float(radius)
    if speeds is not None:
        spec["speeds"] = [float(v) for v in speeds]
    if accel is not None:
        spec["accel"] = float(accel)
    if pause:
        spec["pause"] = float(pause)
    if jitter:
        spec["jitter"] = float(jitter)
        spec["jitter_freq"] = float(jitter_freq)
    return spec


# --------------------------------------------------------------------- static
def static_map() -> Scenario:
    return Scenario(
        name="static_map",
        description="No dynamic target. Baseline docking run on the guide map.",
        tags=("static",),
    )


def static_clutter() -> Scenario:
    return Scenario(
        name="static_clutter",
        description="Guide map plus one box narrowing the diagonal aisle (static avoidance).",
        furniture=[list(DEFAULT_FURNITURE[0]), [5.1, 3.2, 5.9, 4.0]],
        tags=("static",),
    )


# -------------------------------------------------------------------- dynamic
def crossing() -> Scenario:
    return Scenario(
        name="crossing",
        description="One visible target crossing the aisle in front of the robot.",
        targets=[target([[2.7, 0.35], [2.7, 1.7], [2.7, 3.1]], speed=0.35, delay=1.0,
                        name="crosser", speeds=[0.35, 0.50], accel=0.6, pause=0.4,
                        jitter=0.03)],
        tags=("dynamic", "visible"),
    )


def head_on() -> Scenario:
    return Scenario(
        name="head_on",
        description="Visible target driving straight towards the robot in the same aisle.",
        targets=[target([[6.5, 1.5], [3.8, 1.5], [1.0, 1.5]], speed=0.40, delay=0.0,
                        name="oncoming", speeds=[0.35, 0.55], accel=0.7, pause=0.3,
                        jitter=0.03)],
        tags=("dynamic", "visible"),
    )


def blind_wall1() -> Scenario:
    """Default map: target hidden behind wall_1 crosses the corridor at the wall tip."""
    return Scenario(
        name="blind_wall1",
        description="Target occluded by wall_1 rounds the wall tip into the robot's path.",
        targets=[target([[2.4, 5.2], [3.1, 3.5], [3.6, 2.65], [5.0, 3.10], [6.2, 2.8]],
                        speed=0.50, delay=3.0, name="hider",
                        speeds=[0.55, 0.40, 0.60, 0.45], accel=0.6, pause=0.4, jitter=0.025)],
        tags=("dynamic", "occlusion"),
    )


def blind_wall1_fast() -> Scenario:
    return Scenario(
        name="blind_wall1_fast",
        description="Same blind corner as blind_wall1 with a fast target (0.80 m/s).",
        targets=[target([[2.4, 5.2], [3.1, 3.5], [3.6, 2.65], [5.0, 3.10], [6.2, 2.8]],
                        speed=0.80, delay=3.4, name="hider",
                        speeds=[0.85, 0.65, 0.85, 0.70], accel=1.0, pause=0.2, jitter=0.025)],
        tags=("dynamic", "occlusion"),
    )


def corner() -> Scenario:
    """L-corner: the robot rounds a wall end into a room it cannot see into."""
    return Scenario(
        name="corner",
        description="L-corner scene; the target emerges at the blind wall end into the turn.",
        start=(0.6, 0.8, 0.0), dock=(5.0, 6.4, 0.0),
        walls=[list(w) for w in CORNER_WALLS],
        furniture=[list(f) for f in CORNER_FURNITURE],
        targets=[target([[5.2, 5.2], [6.2, 4.4], [7.0, 3.65], [8.2, 3.9], [8.6, 5.6]],
                        speed=0.45, delay=7.5, name="hider",
                        speeds=[0.50, 0.35, 0.55, 0.45], accel=0.7, pause=0.3, jitter=0.035)],
        tags=("dynamic", "occlusion"),
    )


def corner_fast() -> Scenario:
    sc = corner()
    sc.name = "corner_fast"
    sc.description = "L-corner scene with a fast hidden target (0.85 m/s)."
    sc.targets = [target([[5.2, 5.2], [6.2, 4.4], [7.0, 3.65], [8.2, 3.9], [8.6, 5.6]],
                         speed=0.85, delay=7.5, name="hider",
                         speeds=[0.95, 0.65, 1.00, 0.85], accel=1.2, pause=0.2, jitter=0.03)]
    return sc


def corner_two() -> Scenario:
    """L-corner with one hidden target plus one visible target in the corridor."""
    sc = corner()
    sc.name = "corner_two"
    sc.description = "L-corner with two targets: one hidden at the wall end, one visible."
    sc.targets = [
        target([[5.2, 5.2], [6.2, 4.4], [7.0, 3.65], [8.2, 3.9], [8.6, 5.6]],
               speed=0.45, delay=7.5, name="hider",
               speeds=[0.50, 0.35, 0.55, 0.45], accel=0.7, pause=0.3, jitter=0.035),
        target([[3.4, 5.0], [3.4, 6.1], [3.4, 7.2]], speed=0.25, delay=0.0, name="patrol",
               speeds=[0.25, 0.35], accel=0.4, pause=1.0, jitter=0.02),
    ]
    return sc


def general_pillar() -> Scenario:
    """Unseen map: one free-standing pillar, the target orbits it.

    The occluder is finite, so the emergence region is an arc rather than a wall tip -
    a different geometry from every tuning scene, and the robot has room to swing wide.
    """
    return Scenario(
        name="general_pillar",
        description="Unseen map: target orbits a free-standing pillar in an open room.",
        start=(0.8, 0.8, 0.0), dock=(8.8, 7.0, 0.0),
        walls=[list(w) for w in PILLAR_WALLS],
        furniture=[list(f) for f in PILLAR_FURNITURE],
        targets=[target([[4.3, 6.6], [6.8, 4.6], [4.3, 1.2], [1.8, 4.6]],
                        speed=0.55, delay=2.5, name="orbiter",
                        speeds=[0.60, 0.50, 0.65], accel=0.7, pause=0.3,
                        jitter=0.03)],
        tags=("dynamic", "occlusion", "unseen"),
    )


def general_door() -> Scenario:
    """Unseen map: a 1.6 m doorway; the target patrols the far room behind the wall.

    The doorway is the occlusion boundary: the robot can see the far room only once it
    is inside the door, and the target (which does not react) may be right there.
    """
    return Scenario(
        name="general_door",
        description="Unseen map: 1.6 m doorway, target patrols the far room hidden by the wall.",
        start=(1.2, 1.2, 0.0), dock=(8.7, 4.4, 0.0),
        walls=[list(w) for w in DOOR_WALLS],
        furniture=[list(f) for f in DOOR_FURNITURE],
        targets=[target([[4.2, 1.0], [4.2, 4.0], [4.2, 7.0]], speed=0.50, delay=4.0,
                        name="patrol", speeds=[0.55, 0.45], accel=0.8, pause=0.4,
                        jitter=0.03)],
        tags=("dynamic", "occlusion", "unseen"),
    )


def held_tjunction() -> Scenario:
    """Held-out map: a T junction, the target patrols behind a wall end.

    The robot has to round the west end of a 3.4 m wall; until it does, the corridor
    behind the wall (where the target patrols) is invisible.  Different from every
    tuning scene in both the occluder and the manoeuvre.
    """
    return Scenario(
        name="held_tjunction",
        description="Held-out map: T junction, target patrols the corridor behind a wall end.",
        start=(0.8, 0.8, 0.0), dock=(8.8, 6.6, 0.0),
        walls=[list(w) for w in TJUNC_WALLS],
        furniture=[list(f) for f in TJUNC_FURNITURE],
        targets=[target([[5.6, 5.9], [7.8, 5.9]], speed=0.55, delay=3.0, name="patrol",
                        speeds=[0.60], accel=0.8, pause=0.3, jitter=0.03)],
        tags=("dynamic", "occlusion", "unseen"),
    )


def held_corridor24() -> Scenario:
    """Held-out map: a 2.3 m corridor between two long walls, entered from one end.

    A wider version of the squeeze at a different angle: the corridor mouth is blind
    until the robot rounds the wall end, and there is just about enough room to stand
    aside - which is exactly the case the hybrid switch is supposed to handle.
    """
    return Scenario(
        name="held_corridor24",
        description="Held-out map: 2.3 m corridor, target patrols inside it, mouth is blind.",
        start=(0.6, 1.2, 0.0), dock=(9.0, 6.4, 0.0),
        walls=[list(w) for w in CORRIDOR_WALLS],
        furniture=[list(f) for f in CORRIDOR_FURNITURE],
        targets=[target([[1.5, 3.2], [6.2, 3.2]], speed=0.60, delay=3.5, name="inside",
                        speeds=[0.60], accel=0.9, pause=0.2, jitter=0.03)],
        tags=("dynamic", "occlusion", "unseen"),
    )


ALL = [static_map, static_clutter, crossing, head_on, blind_wall1,
       blind_wall1_fast, corner, corner_fast, corner_two,
       general_pillar, general_door, held_tjunction, held_corridor24]

# scenarios used for the main randomised benchmark (tuning set)
DYNAMIC = ["crossing", "head_on", "blind_wall1", "blind_wall1_fast",
           "corner", "corner_fast", "corner_two"]
# independent test set (never used for tuning)
UNSEEN = ["general_pillar", "general_door"]
# held out from every tuning decision: used once, at the end, to check the hybrid
HELD_OUT = ["held_tjunction", "held_corridor24"]

BUILDERS = {}
for _fn in ALL:
    BUILDERS[_fn().name] = _fn


def get(name: str) -> Scenario:
    if name not in BUILDERS:
        raise KeyError(f"unknown scenario '{name}'; available: {sorted(BUILDERS)}")
    return BUILDERS[name]()


def build_all() -> list[Scenario]:
    return [fn() for fn in ALL]





