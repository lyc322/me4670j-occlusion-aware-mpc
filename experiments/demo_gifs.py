"""Animated demo material: one GIF per method + side-by-side comparison GIFs.

    python -m experiments.demo_gifs            # everything (about 6 minutes)
    python -m experiments.demo_gifs --only a_vs_b

Each GIF replays real closed-loop runs: walls, planned path, the target (truth), the
robot with its heading and its trail.  Panels in a comparison GIF share the map and the
time axis, so the difference you see is the decision layer.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

from experiments import scenarios
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
COLOUR = {"A": "#cf222e", "B": "#d29922", "C": "#1a7f37", "D": "#8250df",
          "E": "#0969da", "F": "#bf3989", "Bslow": "#57606a"}
STRIDE = 3          # 0.3 s per GIF frame
FPS = 10

SINGLE = {
    "A": ("corner_fast", 1),
    "B": ("corner_fast", 1),
    "C": ("corner_fast", 1),
    "D": ("blind_wall1_fast", 1),
    "E": ("blind_wall1_fast", 1),
    "F": ("blind_wall1_fast", 1),
}
COMPARE = {
    "a_vs_b_vs_c": ("corner_fast", 1, ("A", "B", "C")),
    "c_vs_d_vs_e": ("blind_wall1_fast", 1, ("C", "D", "E")),
    "door_c_vs_e_vs_f": ("general_door", 8, ("C", "E", "F")),
}


def _collect(scenario, method):
    sim = ClosedLoopSimulator(scenario, method=method, seed=0, record=True)
    result = sim.run()
    frames = result.get("frames") or []
    times = np.arange(0.0, max(result["time"], 0.1) + 0.05, 0.1)
    truth = [np.array([tr.state_at(t)["pos"] for t in times])
             for tr in sim.targets.targets]
    return sim, result, frames, times, truth


def _draw_base(ax, sim, scenario, methods):
    import matplotlib.patches as patches
    world = sim.world
    for rect in world.rects:
        ax.add_patch(patches.Rectangle((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                                       rect.ymax - rect.ymin, color="#8c959f", alpha=0.9))
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot(*world.dock[:2], "o", ms=6, mfc="#1a7f37", mec="black", zorder=5)
    ax.plot(*scenario.start[:2], "o", ms=5, mfc="#0969da", mec="black", zorder=5)
    path = np.asarray(sim.path.points, float)
    ax.plot(path[:, 0], path[:, 1], ":", color="#57606a", lw=0.9, zorder=1)


def _animate(case_name, scenario_name, instance, methods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    scenario = scenarios.get(scenario_name).with_instance(instance)
    data = {}
    for method in methods:
        data[method] = _collect(scenario, method)

    t_end = min(d[1]["time"] for d in data.values())
    if len(methods) == 1:
        t_end = data[methods[0]][1]["time"]
    n_panels = len(methods)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 3.9))
    axes = np.atleast_1d(axes)

    artists = {}
    for ax, method in zip(axes, methods):
        sim, result, frames, times, truth = data[method]
        _draw_base(ax, sim, scenario, methods)
        for pts in truth:
            ax.plot(pts[:, 0], pts[:, 1], "--", color="#b42318", lw=0.8, alpha=0.35)
        colour = COLOUR.get(method, "#0969da")
        trail, = ax.plot([], [], "-", color=colour, lw=1.6, zorder=3)
        body, = ax.plot([], [], "o", ms=9, color=colour, mec="black", zorder=6)
        nose, = ax.plot([], [], "-", color="black", lw=1.2, zorder=7)
        target, = ax.plot([], [], "o", ms=11, mfc="#b42318", mec="black", alpha=0.85,
                          zorder=5)
        label = ax.set_title(f"{method}: {result['status']} {result['time']:.1f} s  "
                             f"min clr {result['min_clear_target']:.2f} m", fontsize=8)
        clock = ax.text(0.02, 0.96, "", transform=ax.transAxes, fontsize=7,
                        va="top", family="monospace")
        artists[method] = (ax, frames, trail, body, nose, target, clock)

    stride_frames = max(1, int(round(t_end / 0.1)) // STRIDE)

    def update(k):
        t = k * STRIDE * 0.1
        for method in methods:
            ax, frames, trail, body, nose, target, clock = artists[method]
            available = [f for f in frames if f["t"] <= t + 1e-9]
            if not available:
                return ()
            frame = available[-1]
            pose = frame["pose"]
            trail.set_data([f["pose"][0] for f in available],
                           [f["pose"][1] for f in available])
            body.set_data([pose[0]], [pose[1]])
            nose.set_data([pose[0], pose[0] + 0.22 * np.cos(pose[2])],
                          [pose[1], pose[1] + 0.22 * np.sin(pose[2])])
            circles = np.asarray(frame["circles"], float).reshape(-1, 3)
            if circles.size:
                target.set_data(circles[:, 0], circles[:, 1])
                target.set_markersize(10)
            else:
                target.set_data([], [])
            clock.set_text(f"t = {pose[0] * 0 + frame['t']:.1f} s")
        return ()

    from matplotlib.animation import FuncAnimation
    anim = FuncAnimation(fig, update, frames=stride_frames, interval=1000 / FPS,
                         blit=False)
    fig.suptitle(f"{scenario_name} #{instance} - same instance, same target; "
                 f"only the decision layer differs", fontsize=9)
    fig.tight_layout()
    out = RESULTS / f"gif_{case_name}.gif"
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"saved {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="demo GIFs")
    parser.add_argument("--only", default=None, help="a single case name")
    args = parser.parse_args(argv)

    names = list(SINGLE) + list(COMPARE)
    for name in names:
        if args.only and name != args.only:
            continue
        if name in COMPARE:
            scenario_name, instance, methods = COMPARE[name]
        else:
            scenario_name, instance = SINGLE[name]
            methods = (name,)
        _animate(name, scenario_name, instance, methods)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
