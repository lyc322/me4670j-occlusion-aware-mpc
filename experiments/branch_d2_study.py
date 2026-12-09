"""Paired branch-planning study across held-out doors, pillars and junctions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.lab_evaluation import footprint_check
from experiments.scenarios import Scenario, general_door, general_pillar, target
from planning.branch_d2 import BranchD2
from simulation.simulator import ClosedLoopSimulator
from simulation.floorplan import floorplan_dataset


FAMILIES = ("door", "pillar", "junction")
METHODS = ("B", "D", "F", "fixed", "single", "branch")


def scene(family, layout, seed):
    rng = np.random.default_rng(seed)
    offset = (-.28, -.12, .13, .27)[layout]
    delay = float(rng.uniform(1.5, 7.5))
    speed = float(rng.uniform(.55, .9))
    y = 3.0 + offset
    if family == "door":
        gap = (1.08, 1.21, 1.39, 1.55)[layout]
        walls = [[3.55, 0., 3.84, y-gap/2], [3.55, y+gap/2, 3.84, 6.0]]
        waypoints = [(4.2, 1.0), (4.2, 5.15)]
    elif family == "pillar":
        walls = [[3.3 + offset, 2.67, 4.19 + offset, 3.55]]
        pedestrian_x = max(4.65, walls[0][2] + .30)
        waypoints = [(pedestrian_x, 4.7), (pedestrian_x, 1.25)]
    else:
        junction = 4.52 + offset
        walls = [[.6, 3.66, 6.6, 5.1], [1.95, 0., junction-.60, 2.35],
                 [junction+.60, 0., 7.25, 2.35]]
        waypoints = [(junction, .65), (junction, 3.0), (1.08, 3.0)]
    people = [] if seed % 5 == 0 else [
        target(waypoints, speed, mode="stop", delay=delay, accel=.9)]
    scenario = Scenario(f"{family}-{layout}", f"{family} geometry {layout}",
                        start=(1.15, y, 0.), dock=(7.07, y, 0.), walls=walls,
                        furniture=[], targets=people, width=8.0, height=6.0, max_steps=360)
    problems = scenario.validate()
    if problems:
        raise ValueError(problems)
    return scenario


def trial(key, capture=False, npc_models=None):
    family, layout, seed, method = key
    if family == "generated":
        floor, _, sc = floorplan_dataset([seed], cols=2, rows=2, npcs=2, door_width=1.4, place_boxes=False)[0]
        sc.max_steps = 480
    else:
        sc = general_door() if family == "prior_door" else (
            general_pillar() if family == "prior_pillar" else scene(family, layout, seed))
    core = method if method in ("B", "D", "F") else "B"
    sim = ClosedLoopSimulator(sc, method=core, seed=seed)
    predictor = None
    if npc_models is not None and family == "generated":
        from experiments.branch_npc_adapter import OnlineNPC
        predictor = OnlineNPC(floor, npc_models)
    planner = None if method in ("B", "D", "F") else BranchD2(sim, method, capture, predictor)
    result = sim.run(risk_diagnostics=False, branch_planner=planner)
    log = result["log"]
    contact, _, gap = footprint_check(log, sc)
    collision = contact is not None or result["status"] == "collision"
    rows = [r["branch_decision"] for r in log if r.get("branch_decision") is not None]
    row = dict(key=key, status=result["status"], safe=bool(result["success"] and not collision),
               contact=bool(collision), gap=gap, time=result["time"],
               cycle_p95=float(np.percentile([r["cycle_ms"] for r in log], 95)),
               active_steps=sum(q["active"] for q in rows),
               slow_steps=sum(abs(r["applied_v"]) < .08 and r["t"] > 1 for r in log),
               useful_view_steps=sum(q.get("resolved_fraction", 0) > .25 for q in rows),
               real_yield_steps=sum(q["mode"] == "observed_yield" for q in rows),
               backup_shortfall_steps=sum(q.get("backup_gap", 0) < 0 for q in rows),
               deadline=sc.max_steps * sim.robot.dt)
    return row, log, sc


def worker(key):
    return trial(key)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--study", choices=("pilot", "matrix", "ablation", "regression", "generated"), default="matrix")
    args = p.parse_args()
    if args.study == "pilot":
        jobs = product(FAMILIES, (1,), (202, 205), ("B", "F", "fixed", "single", "branch"))
    elif args.study == "regression":
        jobs = product(("prior_door", "prior_pillar"), (0,), (221,), METHODS)
    elif args.study == "generated":
        jobs = product(("generated",), (0,), (951, 952, 953, 954), ("B", "F", "branch"))
    else:
        jobs = product(FAMILIES, range(4), range(310,315),
                       METHODS if args.study == "matrix" else ("no_memory",))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = {tuple(json.loads(line)["key"]) for line in args.out.read_text().splitlines()} if args.out.exists() else set()
    pending = [key for key in jobs if key not in completed]
    print(f"{len(completed)} completed; {len(pending)} new", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("a", encoding="utf-8") as f:
        for n, future in enumerate(as_completed([pool.submit(worker, key) for key in pending]), 1):
            print(json.dumps(future.result(), allow_nan=False), file=f, flush=True)
            if n % 20 == 0 or n == len(pending):
                print(f"{n}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
