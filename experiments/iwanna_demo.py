"""Run the trap house: barriers that fire when the robot gets there.

``simulation/iwanna.py`` times every barrier from the robot's own estimated arrival,
so waiting does not help: the trap is where the robot is.  This script drives the
four controllers through it, records where each one dies, and draws both the scene
and a timeline of trap firings against the runs.

    python -m experiments.iwanna_demo
    python -m experiments.iwanna_demo --traps 8

Writes ``results/iwanna.{json,md}`` and two figures.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from experiments.study_common import markdown_table
from simulation.iwanna import build_iwanna
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
METHODS = ("A", "B", "C", "D")


def run_method(scene, method: str):
    sim = ClosedLoopSimulator(scene.scenario(), method=method, seed=0, record=True)
    result = sim.run()
    log = result["log"]
    collision = result["collisions"][0] if result["collisions"] else None
    death_t = float(collision["t"]) if collision else float(result["time"])
    passed = sum(1 for trap in scene.traps if trap.fires_at_s <= death_t)
    point = None
    if collision is not None:
        near = min(log, key=lambda row: abs(row["t"] - death_t))
        point = (near["x"], near["y"])
    return {
        "method": method,
        "status": result["status"],
        "success": bool(result["success"]),
        "time_s": round(result["time"], 2),
        "died_at_s": round(death_t, 2),
        "collision_type": collision["type"] if collision else None,
        "collision_xy": [round(v, 2) for v in point] if point else None,
        "traps_reached": passed,
        "min_clear_target_m": round(result["min_clear_target"], 3),
        "path": np.asarray(result["path_points"], dtype=float).tolist(),
    }


def figure_scene(scene, runs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.4, 7.6))
    for xmin, ymin, xmax, ymax in scene.plan.walls:
        ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                   facecolor="#3f4550", edgecolor="none"))
    colors = {"A": "#8250df", "B": "#1f6feb", "C": "#cf222e", "D": "#2da44e"}
    styles = {"sweeper": "X", "sliding_wall": "s", "crusher": "^", "late_gate": "D"}
    for trap in scene.traps:
        ax.plot(*trap.xy, marker=styles.get(trap.kind, "o"), ms=11,
                markerfacecolor="none", markeredgecolor="#e8590c", mew=1.8)
        ax.annotate(f"{trap.kind}\n{trap.fires_at_s:.1f} s", trap.xy,
                    textcoords="offset points", xytext=(6, 6), fontsize=6.5,
                    color="#78350f")
    for run in runs:
        path = np.asarray(run["path"], dtype=float)
        if len(path) > 1:
            ax.plot(path[:, 0], path[:, 1], "-", lw=2.0, color=colors[run["method"]],
                    label=f"{run['method']}: {run['status']} at {run['died_at_s']:.1f} s")
        if run["collision_xy"]:
            ax.plot(*run["collision_xy"], "x", ms=12, color=colors[run["method"]],
                    mew=2.4)
    ax.plot(scene.plan.start[0], scene.plan.start[1], "o", ms=10, color="#0969da")
    ax.plot(scene.plan.dock[0], scene.plan.dock[1], "*", ms=17, color="#cf222e")
    ax.set_xlim(0, scene.plan.width)
    ax.set_ylim(0, scene.plan.height)
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title(f"trap house: {len(scene.traps)} barriers timed to the robot's own "
                 f"arrival, route {scene.route_length} m", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def figure_timeline(scene, runs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.4, 3.8))
    for trap in scene.traps:
        ax.axvline(trap.fires_at_s, color="#e8590c", ls=":", lw=1.2, alpha=0.8)
    colors = {"A": "#8250df", "B": "#1f6feb", "C": "#cf222e", "D": "#2da44e"}
    for i, run in enumerate(runs):
        ax.hlines(i, 0, run["died_at_s"], color=colors[run["method"]], lw=6,
                  alpha=0.85)
        ax.plot(run["died_at_s"], i, "x", ms=11, color=colors[run["method"]], mew=2.5)
        ax.annotate(f"{run['status']} ({run['traps_reached']}/{len(scene.traps)} traps)",
                    (run["died_at_s"], i), textcoords="offset points",
                    xytext=(8, 5), fontsize=8)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([f"method {run['method']}" for run in runs])
    ax.set_xlabel("time (s)   dotted lines: when a barrier fires")
    ax.set_title("how far each controller got before a trap", fontsize=10)
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="trap house, timed to the robot")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--traps", type=int, default=6)
    args = parser.parse_args(argv)

    scene = build_iwanna(args.seed, traps=args.traps)
    print(f"  trap house seed {args.seed}: route {scene.route_length} m, "
          f"{len(scene.traps)} traps at "
          f"{[trap.fires_at_s for trap in scene.traps]} s")

    runs = []
    for method in METHODS:
        run = run_method(scene, method)
        runs.append(run)
        print(f"  {method}: {run['status']:9s} {run['died_at_s']:6.2f} s  "
              f"{run['collision_type'] or '-':8s} traps reached {run['traps_reached']}/"
              f"{len(scene.traps)}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "iwanna.json").write_text(json.dumps({
        "seed": args.seed,
        "route_length_m": scene.route_length,
        "traps": [{"name": trap.name, "kind": trap.kind, "xy": list(trap.xy),
                   "fires_at_s": trap.fires_at_s, "radius": trap.radius}
                  for trap in scene.traps],
        "runs": [{k: v for k, v in run.items() if k != "path"} for run in runs],
    }, indent=2), encoding="utf-8")
    figure_scene(scene, runs, RESULTS / "fig_iwanna.png")
    figure_timeline(scene, runs, RESULTS / "fig_iwanna_timeline.png")

    (RESULTS / "iwanna.md").write_text(
        "# The trap house\n\n"
        f"Route {scene.route_length} m through a maze of single-block rooms. Every\n"
        "barrier is timed from the robot's own estimated arrival along that route, so\n"
        "waiting does not open a gap: the barrier is where the robot is.\n\n"
        + markdown_table([{k: run[k] for k in ("method", "status", "died_at_s",
                                               "collision_type", "traps_reached",
                                               "min_clear_target_m")}
                          for run in runs],
                         columns=[("method", "method"), ("status", "status"),
                                  ("died_at_s", "ended [s]"),
                                  ("collision_type", "hit"),
                                  ("traps_reached", "traps passed"),
                                  ("min_clear_target_m", "worst clearance [m]")])
        + "\n\nFigures: `results/fig_iwanna.png` (scene and trajectories),\n"
          "`results/fig_iwanna_timeline.png` (trap firings against each run).\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'iwanna.json'}")
    print(f"wrote {RESULTS / 'iwanna.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
