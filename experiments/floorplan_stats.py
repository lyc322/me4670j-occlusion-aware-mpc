"""Geometry statistics of the polyomino house generator.

One house is a curiosity; the generator is only useful if the *distribution* of
houses is sensible.  This script builds many of them and reports the numbers that
matter for the experiments downstream:

* how many rooms a house has, and how their shapes are split between squares,
  dominoes and L-shaped rooms (the tetromino vocabulary);
* how the room area and aspect ratio are distributed;
* how many doorways and wall rectangles a house needs (the ray caster pays for
  every rectangle);
* how often the generated house is actually drivable, which is the only pass/fail
  criterion that matters here.

    python -m experiments.floorplan_stats
    python -m experiments.floorplan_stats --houses 60

Writes ``results/floorplan_stats.{json,md}``, a per-house CSV and a figure.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter

import numpy as np

from experiments.study_common import csv_rows, markdown_table
from simulation.behaviors import build_population
from simulation.floorplan import generate_floorplan, place_furniture

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def house_stats(seed: int):
    plan = generate_floorplan(seed)
    specs = build_population(plan, seed, npcs=3, movers=1)
    routes = [np.asarray(spec["waypoints"], dtype=float) for spec in specs]
    place_furniture(plan, routes, seed)
    scenario = plan.scenario(f"house_{seed}", npcs=specs)
    problems = scenario.validate()

    areas, aspects = [], []
    for room in plan.rooms:
        xmin, ymin, xmax, ymax = room.bbox(plan.block)
        areas.append(room.area(plan.block))
        w, h = max(xmax - xmin, 1e-6), max(ymax - ymin, 1e-6)
        aspects.append(max(w, h) / min(w, h))
    return {
        "seed": int(seed),
        "rooms": len(plan.rooms),
        "squares": sum(1 for r in plan.rooms if r.shape == "square"),
        "dominoes": sum(1 for r in plan.rooms if r.shape == "domino"),
        "ls": sum(1 for r in plan.rooms if r.shape == "L"),
        "doors": len(plan.doors),
        "wall_rects": len(plan.walls),
        "furniture": len(plan.furniture),
        "mean_area_m2": round(float(np.mean(areas)), 2),
        "min_area_m2": round(float(np.min(areas)), 2),
        "max_area_m2": round(float(np.max(areas)), 2),
        "mean_aspect": round(float(np.mean(aspects)), 2),
        "max_aspect": round(float(np.max(aspects)), 2),
        "scenario_valid": len(problems) == 0,
        "invalid_points": len(problems),
    }


def plannable_rate(rows, sample: int = 12):
    """How many of the sampled houses the global planner can route end to end."""
    from planning.global_planner import GlobalPlanner
    from simulation.world import World

    ok = 0
    seeds = [row["seed"] for row in rows][:sample]
    for seed in seeds:
        plan = generate_floorplan(seed)
        specs = build_population(plan, seed, npcs=3, movers=1)
        place_furniture(plan, [np.asarray(s["waypoints"], dtype=float) for s in specs], seed)
        world = World(plan.scenario(f"h{seed}").config()["map"], 0.17, 0.25)
        planner = GlobalPlanner(world, 0.17, 0.05, 0.06)
        ok += planner.plan(world.start, world.dock, 0.55) is not None
    return ok, len(seeds)


def plot(rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
    ax = axes[0]
    ax.hist([r["rooms"] for r in rows], bins=range(4, 16), color="#1f6feb",
            edgecolor="white")
    ax.set_xlabel("rooms per house")
    ax.set_ylabel("houses")
    ax.set_title("room count", fontsize=10)

    ax = axes[1]
    labels = ("square", "domino", "L")
    counts = [sum(r["squares"] for r in rows), sum(r["dominoes"] for r in rows),
              sum(r["ls"] for r in rows)]
    ax.bar(labels, counts, color=["#2da44e", "#bf8700", "#8250df"])
    for i, value in enumerate(counts):
        ax.text(i, value, str(value), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("rooms over all houses")
    ax.set_title("room shapes (tetromino vocabulary)", fontsize=10)

    ax = axes[2]
    ax.scatter([r["mean_area_m2"] for r in rows], [r["doors"] for r in rows],
               s=36, color="#cf222e")
    ax.set_xlabel("mean room area (m2)")
    ax.set_ylabel("doorways")
    ax.set_title("area against connectivity", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="statistics of the house generator")
    parser.add_argument("--houses", type=int, default=40)
    args = parser.parse_args(argv)

    rows = [house_stats(seed) for seed in range(args.houses)]
    valid = sum(1 for r in rows if r["scenario_valid"])
    ok, sample = plannable_rate(rows)
    print(f"  {len(rows)} houses: {valid} valid scenarios, {ok}/{sample} plannable")

    summary = {
        "houses": len(rows),
        "valid_scenarios": valid,
        "plannable": f"{ok}/{sample}",
        "rooms_mean": round(float(np.mean([r["rooms"] for r in rows])), 2),
        "rooms_range": [min(r["rooms"] for r in rows), max(r["rooms"] for r in rows)],
        "shape_share": {
            "square": round(float(np.mean([r["squares"] / r["rooms"] for r in rows])), 3),
            "domino": round(float(np.mean([r["dominoes"] / r["rooms"] for r in rows])), 3),
            "L": round(float(np.mean([r["ls"] / r["rooms"] for r in rows])), 3),
        },
        "doors_mean": round(float(np.mean([r["doors"] for r in rows])), 2),
        "wall_rects_mean": round(float(np.mean([r["wall_rects"] for r in rows])), 2),
        "furniture_mean": round(float(np.mean([r["furniture"] for r in rows])), 2),
        "area_m2": {"mean": round(float(np.mean([r["mean_area_m2"] for r in rows])), 2),
                    "min": round(float(np.min([r["min_area_m2"] for r in rows])), 2),
                    "max": round(float(np.max([r["max_area_m2"] for r in rows])), 2)},
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "floorplan_stats.json").write_text(
        json.dumps({"summary": summary, "houses": rows}, indent=2), encoding="utf-8")
    csv_rows(RESULTS / "floorplan_stats.csv", rows, list(rows[0].keys()))
    plot(rows, RESULTS / "fig_floorplan_stats.png")

    (RESULTS / "floorplan_stats.md").write_text(
        "# Polyomino house generator: statistics\n\n"
        f"{len(rows)} houses, two-block grid 5 x 4, rooms merged from one to three blocks.\n\n"
        + markdown_table([{
            "metric": "valid scenarios", "value": f"{valid}/{len(rows)}"},
            {"metric": "plannable (sampled)", "value": f"{ok}/{sample}"},
            {"metric": "rooms per house (mean / range)",
             "value": f"{summary['rooms_mean']} / {summary['rooms_range'][0]}-"
                      f"{summary['rooms_range'][1]}"},
            {"metric": "shape share (square / domino / L)",
             "value": " / ".join(f"{v * 100:.0f} %"
                                 for v in summary["shape_share"].values())},
            {"metric": "doorways per house", "value": f"{summary['doors_mean']}"},
            {"metric": "wall rectangles per house", "value": f"{summary['wall_rects_mean']}"},
            {"metric": "furniture per house", "value": f"{summary['furniture_mean']}"},
            {"metric": "room area m2 (mean / min / max)",
             "value": f"{summary['area_m2']['mean']} / {summary['area_m2']['min']} / "
                      f"{summary['area_m2']['max']}"}],
            columns=[("metric", "metric"), ("value", "value")], digits=None)
        + "\n\nFigure: `results/fig_floorplan_stats.png`. Per-house rows:\n"
          "`results/floorplan_stats.csv`.\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'floorplan_stats.json'}")
    print(f"wrote {RESULTS / 'floorplan_stats.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
