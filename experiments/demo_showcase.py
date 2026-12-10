"""Demo material: one figure per "what does this method buy you" contrast.

    python -m experiments.demo_showcase

Produces ``results/demo_<case>.png`` (one panel per method, same instance) and
``results/demo_scoreboard.png`` (success / clearance of the variants on the shared
instances).  The cases are picked so that each transition is visible in the picture:

    a_vs_b        corner_fast i=1    A collides, B docks
    b_vs_c        corner_fast i=2    B collides, C docks with margin
    c_vs_d1       blind_wall1_fast i=1   C collides, D/E/F dock
    d1_vs_d2      blind_wall1_fast i=4   C and D collide, E/F dock
    door_peek     general_door i=8       C and D collide at the doorway, E/F dock
    f_margin      corner_fast i=8        all dock; E's margin collapses, F keeps it
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

from experiments import scenarios
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

CASES = [
    ("a_vs_b", "corner_fast", 1, ("A", "B", "C")),
    ("b_vs_c", "corner_fast", 2, ("A", "B", "C")),
    ("c_vs_d1", "blind_wall1_fast", 1, ("C", "D", "E")),
    ("d1_vs_d2", "blind_wall1_fast", 4, ("C", "D", "E", "F")),
    ("door_peek", "general_door", 8, ("C", "D", "E", "F")),
    ("f_margin", "corner_fast", 8, ("C", "E", "F")),
]
COLOUR = {"A": "#cf222e", "B": "#d29922", "C": "#1a7f37", "D": "#8250df",
          "E": "#0969da", "F": "#bf3989", "Bslow": "#57606a"}


def _world(ax, world, scenario):
    import matplotlib.patches as patches
    for rect in world.rects:
        ax.add_patch(patches.Rectangle((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                                       rect.ymax - rect.ymin, color="#8c959f", alpha=0.9))
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot(*world.dock[:2], "o", ms=7, mfc="#1a7f37", mec="black")
    ax.plot(*scenario.start[:2], "o", ms=6, mfc="#0969da", mec="black")


def _run(scenario, method):
    sim = ClosedLoopSimulator(scenario, method=method, seed=0)
    result = sim.run()
    return sim, result


def panel(ax, scenario, method, title=True):
    sim, result = _run(scenario, method)
    world = sim.world
    _world(ax, world, scenario)
    path = np.asarray(sim.path.points, float)
    ax.plot(path[:, 0], path[:, 1], ":", color="#57606a", lw=1.0)

    log = result["log"]
    xs = np.array([row["x"] for row in log])
    ys = np.array([row["y"] for row in log])
    # target truth over the same interval
    times = np.arange(0.0, max(result["time"], 1.0) + 0.05, 0.1)
    for track in sim.targets.targets:
        pts = np.array([track.state_at(t)["pos"] for t in times])
        ax.plot(pts[:, 0], pts[:, 1], "--", color="#b42318", lw=1.0, alpha=0.8)

    colour = COLOUR.get(method, "#0969da")
    ax.plot(xs, ys, "-", color=colour, lw=2.0, label=method)
    ax.plot(xs[-1], ys[-1], "s", color=colour, ms=5)

    # the closest approach
    if log:
        row = min(log, key=lambda r: r["clear_target"])
        if row["clear_target"] < 1.0:
            ax.plot(row["x"], row["y"], "o", ms=8, mfc="none", mec="#b42318", mew=1.2)
        if result["status"] == "collision":
            ax.plot(xs[-1], ys[-1], "X", ms=12, color="#b42318", mec="black")

    if title:
        ax.set_title(f"{method}: {result['status']}  {result['time']:.1f} s  "
                     f"min clr {result['min_clear_target']:.2f} m", fontsize=9)
    return result


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name, scenario_name, instance, methods in CASES:
        scenario = scenarios.get(scenario_name).with_instance(instance)
        fig, axes = plt.subplots(1, len(methods), figsize=(4.1 * len(methods), 4.4))
        axes = np.atleast_1d(axes)
        for ax, method in zip(axes, methods):
            panel(ax, scenario, method)
        fig.suptitle(f"{scenario_name} #{instance}: same instance, same start, "
                     f"same target - only the decision layer differs", fontsize=10)
        fig.tight_layout()
        out = RESULTS / f"demo_{name}.png"
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print("saved", out)

    # ------------------------------------------------------------ scoreboard
    rows = []
    for f in ("benchmark_random_D.json", "benchmark_random_E.json",
              "benchmark_random_F.json", "benchmark_bslow.json"):
        path = RESULTS / f
        if path.exists():
            rows += json.load(open(path, encoding="utf-8"))
    dyn = [r for r in rows if "static" not in r["scenario"]]
    methods = ["C", "D", "E", "F", "Bslow"]
    success, coll, clear = [], [], []
    for m in methods:
        sub = [r for r in dyn if r["method"] == m]
        success.append(100.0 * sum(r["success"] for r in sub) / max(len(sub), 1))
        coll.append(sum(r["status"] == "collision" for r in sub))
        clr = [r["min_clear_target"] for r in sub if r["min_clear_target"] < 1e2]
        clear.append(float(np.median(clr)) if clr else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    x = np.arange(len(methods))
    bars = axes[0].bar(x, success, color=[COLOUR[m] for m in methods])
    axes[0].set_xticks(x, methods)
    axes[0].set_ylim(70, 100)
    axes[0].set_ylabel("docking success [%]  (60 shared instances)")
    axes[0].set_title("success rate")
    for bar, value, collisions in zip(bars, success, coll):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.4,
                     f"{value:.1f}%\n{collisions} coll", ha="center", fontsize=7)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, clear, color=[COLOUR[m] for m in methods])
    axes[1].set_xticks(x, methods)
    axes[1].set_ylabel("median minimum clearance [m]")
    axes[1].set_title("safety margin")
    for i, value in enumerate(clear):
        axes[1].text(i, value + 0.01, f"{value:.2f}", ha="center", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("C fixed stand-off  |  D + directional commit  |  E reachability  |  "
                 "F hybrid  |  B-slow = 'just drive slower'", fontsize=9)
    fig.tight_layout()
    out = RESULTS / "demo_scoreboard.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
