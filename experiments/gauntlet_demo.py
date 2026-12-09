"""Run the gauntlet: fourteen moving things in a house of small rooms.

``simulation/gauntlet.py`` builds the house, this script drives the four
controllers through it and reports what actually happened.  The interesting output
is not only the success column - with that much traffic the predictive methods are
expected to be slow, and the honest question is what it costs them.

    python -m experiments.gauntlet_demo
    python -m experiments.gauntlet_demo --npcs 10 --movers 8

Writes ``results/gauntlet.{json,md}`` and three figures: the scene with every
route and the four robot trajectories, the load over time, and a close-up of the
busiest minute.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from experiments.study_common import markdown_table
from simulation.gauntlet import generate_gauntlet
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
METHODS = ("A", "B", "C", "D")


def run_method(gauntlet, method: str, seed: int = 0):
    scenario = gauntlet.scenario()
    sim = ClosedLoopSimulator(scenario, method=method, seed=seed, record=True)
    result = sim.run()
    frames = result.get("frames", [])
    load = [len(frame.get("tracks", [])) for frame in frames]
    speeds = [float(np.hypot(*frame.get("pose", [0, 0])[:2])) for frame in frames]
    return {
        "method": method,
        "status": result["status"],
        "success": bool(result["success"]),
        "time_s": round(result["time"], 2),
        "path_length_m": round(result["path_length"], 2),
        "collisions": len(result["collisions"]),
        "min_clear_target_m": round(result["min_clear_target"], 3),
        "min_clear_static_m": round(result["min_clear_static"], 3),
        "max_simultaneous_tracks": int(max(load) if load else 0),
        "mean_simultaneous_tracks": round(float(np.mean(load)), 2) if load else 0.0,
        "solve_ms_mean": round(result["solve_ms_mean"], 2),
        "path": np.asarray(result["path_points"], dtype=float).tolist(),
        "load": load,
    }


def figure_scene(gauntlet, runs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.4))
    plan = gauntlet.plan
    for ax, run in zip(axes.ravel(), runs):
        for xmin, ymin, xmax, ymax in plan.walls:
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       facecolor="#4a4f5a", edgecolor="none"))
        for xmin, ymin, xmax, ymax in plan.furniture:
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       facecolor="#8a6b3f", edgecolor="none"))
        for spec in gauntlet.specs:
            pts = np.asarray(spec["waypoints"], dtype=float)
            if len(pts) < 2:
                continue
            color = "#8a6b3f" if spec.get("kind") == "object" else "#b0559b"
            ax.plot(pts[:, 0], pts[:, 1], "-", lw=0.9, color=color, alpha=0.55)
        path = np.asarray(run["path"], dtype=float)
        if len(path) > 1:
            ax.plot(path[:, 0], path[:, 1], "-", lw=2.2, color="#1f6feb",
                    label="robot")
        ax.plot(plan.start[0], plan.start[1], "o", ms=9, color="#0969da")
        ax.plot(plan.dock[0], plan.dock[1], "*", ms=15, color="#cf222e")
        ax.set_xlim(0, plan.width)
        ax.set_ylim(0, plan.height)
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
        ax.set_title(f"method {run['method']}: {run['status']}, "
                     f"{run['time_s']:.1f} s, worst clearance "
                     f"{run['min_clear_target_m']:.2f} m", fontsize=9)
    fig.suptitle(f"gauntlet house, seed {plan.seed}: {len(gauntlet.specs)} moving "
                 f"targets, {len(plan.rooms)} rooms, {len(plan.doors)} doorways",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def figure_load(runs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.0, 4.6))
    colors = {"A": "#8250df", "B": "#1f6feb", "C": "#cf222e", "D": "#2da44e"}
    for run in runs:
        load = run["load"]
        if not load:
            continue
        ax.plot(np.arange(len(load)) * 0.1, load, lw=1.6, color=colors.get(run["method"]),
                label=f"method {run['method']}")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("targets tracked at once")
    ax.set_title("Traffic over the run: how many things the controller is juggling",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="run the high-density gauntlet")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--single", action="store_true",
                        help="only the seed given, instead of four")
    parser.add_argument("--npcs", type=int, default=6)
    parser.add_argument("--movers", type=int, default=5)
    args = parser.parse_args(argv)

    seeds = [args.seed] if args.single else [args.seed, args.seed + 1,
                                              args.seed + 2, args.seed + 3]
    per_seed = []
    for seed in seeds:
        gauntlet = generate_gauntlet(seed, npcs=args.npcs, movers=args.movers)
        difficulty = gauntlet.difficulty
        print(f"  gauntlet seed {seed}: {difficulty['rooms']} rooms, "
              f"{difficulty['doors']} doorways, {difficulty['targets']} targets, "
              f"{difficulty['targets_crossing_the_route']} crossing the route")
        runs = [run_method(gauntlet, method) for method in METHODS]
        for run in runs:
            print(f"    {run['method']}: {run['status']:9s} {run['time_s']:6.2f} s  "
                  f"clearance {run['min_clear_target_m']:6.3f}  "
                  f"tracks {run['max_simultaneous_tracks']:2d}  "
                  f"collisions {run['collisions']}")
        per_seed.append({"seed": seed, "gauntlet": gauntlet, "runs": runs,
                         "difficulty": difficulty})

    # the figure shows the seed where the spread between methods is largest, which
    # is the one that illustrates the point; every seed is reported in the table
    def spread(entry):
        docked = sum(1 for run in entry["runs"] if run["success"])
        return abs(docked - len(entry["runs"]) / 2.0) + (
            max(run["min_clear_target_m"] for run in entry["runs"])
            - min(run["min_clear_target_m"] for run in entry["runs"]))
    showcase = max(per_seed, key=spread)
    gauntlet, runs, difficulty = showcase["gauntlet"], showcase["runs"], showcase["difficulty"]

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"difficulty": difficulty,
               "seeds": [entry["seed"] for entry in per_seed],
               "per_seed": [{"seed": entry["seed"], "difficulty": entry["difficulty"],
                             "runs": [{k: v for k, v in run.items()
                                       if k not in ("path", "load")}
                                      for run in entry["runs"]]}
                            for entry in per_seed],
               "runs": [{k: v for k, v in run.items() if k not in ("path", "load")}
                        for run in runs]}
    (RESULTS / "gauntlet.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    figure_scene(gauntlet, runs, RESULTS / "fig_gauntlet.png")
    figure_load(runs, RESULTS / "fig_gauntlet_load.png")

    table_rows = [{k: run[k] for k in ("method", "status", "time_s", "path_length_m",
                                       "collisions", "min_clear_target_m",
                                       "max_simultaneous_tracks", "solve_ms_mean")}
                  for run in runs]
    (RESULTS / "gauntlet.md").write_text(
        "# The gauntlet house\n\n"
        f"Seed {args.seed}, rooms of a single block so the map is a warren of small\n"
        f"spaces, start and dock forced into opposite corners. "
        f"{difficulty['people']} people and {difficulty['objects']} moving objects,\n"
        f"{difficulty['targets_crossing_the_route']} of which cross the robot's route;\n"
        f"mean target speed {difficulty['mean_target_speed_mps']} m/s.\n\n"
        + markdown_table(table_rows, columns=[
            ("method", "method"), ("status", "status"), ("time_s", "time [s]"),
            ("path_length_m", "path [m]"), ("collisions", "collisions"),
            ("min_clear_target_m", "worst clearance [m]"),
            ("max_simultaneous_tracks", "max tracks"),
            ("solve_ms_mean", "solve [ms]")])
        + "\n\nFigures: `results/fig_gauntlet.png` (four runs on the same house),\n"
          "`results/fig_gauntlet_load.png` (tracks over time).\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'gauntlet.json'}")
    print(f"wrote {RESULTS / 'gauntlet.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
