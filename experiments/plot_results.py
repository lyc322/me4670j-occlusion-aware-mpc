"""Figures for the report, built from ``results/benchmark.json``.

    python -m experiments.plot_results                 # all figures
    python -m experiments.plot_results --occlusion      # occlusion snapshot figure

Everything is written to ``results/``.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle as MplRect

from experiments import scenarios
from experiments.metrics import group, load

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")
COLORS = {"A": "#c0392b", "B": "#d68910", "C": "#1e8449"}


def _map_axes(ax, world):
    for rect in world.walls:
        ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                             rect.ymax - rect.ymin, color="#555555", zorder=3))
    for rect in world.furniture:
        ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                             rect.ymax - rect.ymin, color="#9e9e9e", zorder=3))
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)


def fig_trajectories(rows, only=None) -> None:
    from simulation.world import World
    from configs import load_all
    cfg = load_all()
    names = [n for n in dict.fromkeys(r["scenario"] for r in rows)]
    if only:
        names = [n for n in names if n in only]
    ncols = 3
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, names):
        scenario = scenarios.get(name)
        world = World(scenario.map_overrides(), cfg["robot"]["robot_radius"],
                      cfg["robot"]["target_radius"])
        _map_axes(ax, world)
        for i, spec in enumerate(scenario.targets):
            pts = np.asarray(spec["waypoints"])
            ax.plot(pts[:, 0], pts[:, 1], ":", color="#b03a2e", lw=1.0, alpha=0.8,
                    zorder=2)
        for method in ("A", "B", "C"):
            runs = [r for r in rows if r["scenario"] == name and r["method"] == method]
            if not runs:
                continue
            run = runs[0]
            log = run.get("log") or []
            if not log:
                continue
            xy = np.array([[r["x"], r["y"]] for r in log])
            ok = run["success"]
            ax.plot(xy[:, 0], xy[:, 1], "-", color=COLORS[method], lw=1.8,
                    alpha=0.9 if ok else 0.6,
                    label=f"{method}{'' if ok else ' (crash)'}")
            if not ok:
                ax.plot(xy[-1, 0], xy[-1, 1], "X", color=COLORS[method], ms=9)
        ax.plot([world.dock[0]], [world.dock[1]], "*", ms=13, color="#2c3e50", zorder=4)
        ax.set_title(f"{name}", fontsize=9)
        ax.legend(fontsize=6, loc="lower right")
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig_trajectories.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_speed_envelope(rows, scenario_name="corner") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for method in ("A", "B", "C"):
        runs = [r for r in rows if r["scenario"] == scenario_name and r["method"] == method]
        if not runs or not runs[0].get("log"):
            continue
        log = runs[0]["log"]
        t = [r["t"] for r in log]
        v = [r["v"] for r in log]
        axes[0].plot(t, v, color=COLORS[method], lw=1.6, label=method)
        if method == "C":
            cap = [r["v_cap"] for r in log]
            axes[0].plot(t, cap, "--", color=COLORS[method], lw=1.0, alpha=0.8,
                         label="C envelope")
            s = [r["s"] for r in log]
            axes[1].plot(s, cap, "--", color=COLORS[method], lw=1.2, label="C envelope")
        axes[1].plot([r["s"] for r in log], v, "-", color=COLORS[method], lw=1.6,
                     label=method)
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("v [m/s]")
    axes[0].set_title(f"command vs time - {scenario_name}")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].set_xlabel("path coordinate s [m]")
    axes[1].set_ylabel("v [m/s]")
    axes[1].set_title("speed profile along the route")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig_speed_envelope.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_metrics(rows) -> None:
    summary = group(rows)
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    metrics = [("success_rate", "docking success rate"), ("collision_rate", "collision rate"),
               ("mean_time", "completion time [s]"), ("min_clear_target_mean",
                                                      "mean min clearance to target [m]")]
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.4))
    axes = axes.ravel()
    x = np.arange(len(names))
    width = 0.26
    for ax, (key, label) in zip(axes, metrics):
        for i, method in enumerate(("A", "B", "C")):
            vals = [summary.get((n, method), {}).get(key, np.nan) for n in names]
            ax.bar(x + (i - 1) * width, vals, width, color=COLORS[method], label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7)
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.2, axis="y")
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig_metrics.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def fig_occlusion(scenario_name="corner", pose=(6.8, 2.6, 0.9)) -> None:
    from configs import load_all
    from perception.occlusion import OcclusionAnalysis
    from planning.risk_model import RiskModel
    from simulation.world import World
    cfg = load_all()
    scenario = scenarios.get(scenario_name)
    world = World(scenario.map_overrides(), cfg["robot"]["robot_radius"],
                  cfg["robot"]["target_radius"])
    analysis = OcclusionAnalysis(world, cfg["perception"]["occlusion"])
    risk = RiskModel(cfg["risk"], cfg["robot"])
    state = analysis.analyse(np.asarray(pose)[:2], risk.v_hidden, risk.horizon,
                             risk.reach_steps)
    reach = state["reach_masks"][-1]
    res = analysis.res
    extent = (0, analysis.nx * res, 0, analysis.ny * res)
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.0))
    panels = [(state["visible"], "#f4d03f", "visible free"),
              (state["shadow"], "#3b3b6b", "shadow (occluded)"),
              (state["frontier"], "#c0392b", "emergence boundary (frontier)"),
              (reach, "#8ab4ff", f"reachable set after {risk.horizon:.1f} s")]
    for ax, (mask, color, title) in zip(axes, panels):
        # masks are indexed [ix, iy]: transpose so that x is horizontal
        ax.imshow(np.ma.masked_where(~mask, mask.astype(float)).T, origin="lower",
                  extent=extent, cmap=ListedColormap([color]), interpolation="nearest",
                  vmin=0, vmax=1)
        for rect in world.walls:
            ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                                 rect.ymax - rect.ymin, color="#555555", zorder=3))
        for rect in world.furniture:
            ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                                 rect.ymax - rect.ymin, color="#9e9e9e", zorder=3))
        ax.plot(pose[0], pose[1], "o", color="#000000", ms=7, zorder=4)
        ax.set_xlim(0, world.width)
        ax.set_ylim(0, world.height)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig_occlusion.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="plot benchmark results")
    parser.add_argument("--json", default=os.path.join(RESULTS_DIR, "benchmark.json"))
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--trajectories-only", action="store_true")
    args = parser.parse_args(argv)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if args.occlusion:
        fig_occlusion()
        return 0
    rows = load(args.json)
    fig_trajectories(rows)
    if not args.trajectories_only:
        fig_speed_envelope(rows)
        fig_metrics(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
