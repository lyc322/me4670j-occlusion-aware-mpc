"""Resumeable final lab experiment matrix. Run from the repository root."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.lab_benchmark import experiment, run
from simulation.dynamic_obstacle import TargetSet


def jobs():
    core = {
        "clear": ("C", "adaptive", "short", "bypass"),
        "oncoming": ("C", "adaptive", "retreat", "fixed_probe"),
        "blocked": ("C", "adaptive", "fixed", "bypass"),
    }
    for layout, (traffic, strategies), seed in product(("base", "offset"), core.items(), range(100, 120)):
        for method in strategies:
            yield ("main", layout, traffic, method, seed, None, None)
    for layout, seed, method in product(("base", "offset"), range(100, 120), ("C", "adaptive")):
        yield ("crossing", layout, "crossing", method, seed, None, None)
    for duration, south, seed, method in product(
        (15.0, 26.0, 42.0), (10.25, 11.25, 12.25), range(200, 204), ("adaptive", "fixed", "bypass")
    ):
        yield ("sweep", "base", "blocked", method, seed, duration, south)
        if method == "adaptive":
            yield ("sweep_short", "base", "blocked", "short", seed, duration, south)
    # A supplementary early-release cell with fresh seeds brackets the
    # short-blockage transition without changing the original sweep cells.
    for south, seed, method in product(
        (10.25, 11.25, 12.25), range(210, 214), ("adaptive", "fixed", "bypass", "short")
    ):
        yield ("sweep_early", "base", "blocked", method, seed, 8.0, south)


def footprint_check(log, scenario):
    """Check the executed disc against walls and linearly interpolated target motion."""
    t = np.array([row["t"] for row in log])
    xy = np.array([(row["x"], row["y"]) for row in log])
    if len(xy) < 2:
        return None, None, None
    start, end = xy[:-1], xy[1:]
    walls = np.array(scenario.walls + scenario.furniture)
    u = np.linspace(0.0, 1.0, 5)[None, :, None, None]
    points = start[:, None, None, :] + u * (end - start)[:, None, None, :]
    gap_xy = np.maximum(np.maximum(walls[None, None, :, :2] - points,
                                   points - walls[None, None, :, 2:]), 0)
    wall_gaps = np.linalg.norm(gap_xy, axis=-1).min(axis=(1, 2)) - 0.17
    dynamic_gaps = np.full(len(start), np.inf)
    for target in TargetSet.from_specs(scenario.targets, 0.25).targets:
        positions = np.array([target.state_at(stamp)["pos"] for stamp in t])
        rel = xy - positions
        delta = np.diff(rel, axis=0)
        denom = np.maximum(np.sum(delta**2, axis=1), 1e-12)
        s = np.clip(-np.sum(rel[:-1] * delta, axis=1) / denom, 0.0, 1.0)
        distances = np.linalg.norm(rel[:-1] + s[:, None] * delta, axis=1) - 0.17 - target.radius
        distances[t[1:] < target.delay] = np.inf
        dynamic_gaps = np.minimum(dynamic_gaps, distances)
    contacts = np.flatnonzero(np.minimum(wall_gaps, dynamic_gaps) < 0)
    return (float(t[contacts[0] + 1]) if len(contacts) else None,
            float(wall_gaps.min()),
            float(dynamic_gaps.min()) if np.isfinite(dynamic_gaps).any() else None)


def evaluate(job):
    block, layout, traffic, method, seed, duration, south = job
    row, log = run(layout, traffic, method, seed, duration, south)
    scenario, *_ = experiment(layout, traffic, seed, duration, south)
    contact, wall_gap, dynamic_gap = footprint_check(log, scenario)
    row.update(job=job, group=block, footprint_contact_s=contact, footprint_wall_gap_m=wall_gap,
               footprint_dynamic_gap_m=dynamic_gap, safe_success=row["success"] and contact is None)
    if row["status"] == "collision" or contact is not None:
        row["safe_success"] = False
    row["transitions"] = [
        [round(step["t"], 2), step["mode"]] for i, step in enumerate(log)
        if step["mode"] is not None and (i == 0 or step["mode"] != log[i-1]["mode"])
    ]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    groups = ("main", "crossing", "sweep", "sweep_short", "sweep_early")
    parser.add_argument("--groups", nargs="+", choices=groups, default=groups)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    complete = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            complete.add(tuple(json.loads(line)["job"]))
    remaining = [job for job in jobs() if job[0] in args.groups and job not in complete]
    print(f"{len(complete)} completed; {len(remaining)} to run", flush=True)
    if not remaining:
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("a", encoding="utf-8") as output:
        futures = {pool.submit(evaluate, job): job for job in remaining}
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            if count == len(remaining) or count % 10 == 0:
                print(f"{count}/{len(remaining)}", flush=True)


if __name__ == "__main__":
    main()
