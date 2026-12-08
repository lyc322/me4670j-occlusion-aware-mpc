"""Compare observation poses with the existing noisy LiDAR and track confirmation."""
import argparse
import json
from pathlib import Path

import numpy as np

from configs import configs
from experiments.lab_benchmark import CorridorSupervisor, LANE, experiment
from perception.tracker import Tracker
from simulation.lidar import Lidar
from simulation.world import Circle, World


def measure():
    cfg = configs()
    for layout in ("base", "offset"):
        scenario, near, entry, south = experiment(layout, "clear", 0)
        world = World(scenario.map_overrides())
        lidar = Lidar(cfg["perception"]["lidar"], world)
        for method in ("fixed_probe", "adaptive"):
            policy = CorridorSupervisor(world, near, entry, south, method)
            point = policy.probe
            path = np.linspace(point[:2], policy.bay[:2], 151)
            wall_margin = float(min(world.wall_clearance(p) for p in path) - world.robot_radius)
            for seed in range(100, 120):
                motion = np.random.default_rng(seed)
                noise = np.random.default_rng(seed + 10000)
                speed = motion.uniform(0.6, 0.8)
                contact_zone_at = (LANE - 0.42 - 2.7) / speed
                tracker = Tracker(cfg["perception"]["tracker"], world, 0.25)
                confirmed_at = None
                for i in range(31):
                    t = i * 0.1
                    y = min(2.7 + speed * t, LANE)
                    scan = lidar.scan(point, [Circle(entry, y, 0.25)], rng=noise)
                    tracker.update(lidar.dynamic_points(scan))
                    tracks = tracker.confirmed()
                    if any(np.linalg.norm(track.pos - [entry, y]) < 0.35 for track in tracks):
                        confirmed_at = t
                        break
                yield {
                    "layout": layout, "method": method, "seed": seed, "view_x_m": float(point[0]),
                    "confirmation_s": confirmed_at,
                    "lead_to_conflict_zone_s": (contact_zone_at - confirmed_at
                                                if confirmed_at is not None else None),
                    "retreat_length_m": float(np.linalg.norm(point[:2] - policy.bay[:2])),
                    "retreat_wall_clearance_m": wall_margin,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(list(measure()), indent=2, allow_nan=False), encoding="utf-8")
