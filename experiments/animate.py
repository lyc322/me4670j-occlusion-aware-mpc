"""Animated GIF of one closed-loop run (no ffmpeg needed: PillowWriter).

    python main.py --scenario corner --method C --gif results/corner_C.gif
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle as MplCircle
from matplotlib.patches import Rectangle as MplRect

SHADOW_CMAP = ListedColormap(["#00000000", "#3b3b6b"])
REACH_CMAP = ListedColormap(["#00000000", "#8ab4ff"])
COLORS = {"A": "#c0392b", "B": "#d68910", "C": "#1e8449"}


def _draw_static(ax, world):
    for rect in world.walls:
        ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                             rect.ymax - rect.ymin, color="#4a4a4a", zorder=3))
    for rect in world.furniture:
        ax.add_patch(MplRect((rect.xmin, rect.ymin), rect.xmax - rect.xmin,
                             rect.ymax - rect.ymin, color="#8e8e8e", zorder=3))
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def animate_run(sim, result: dict, path: str, stride: int = 4, fps: int = 12) -> None:
    world = sim.world
    occl = sim.occlusion
    frames = result.get("frames") or []
    if not frames:
        raise RuntimeError("run has no recorded frames (pass record=True)")
    frames = frames[::max(1, int(stride))]
    res = occl.res
    extent = (0.0, occl.nx * res, 0.0, occl.ny * res)

    fig, ax = plt.subplots(figsize=(8.2, 6.6))
    _draw_static(ax, world)
    path_pts = np.asarray(result["path_points"])
    ax.plot(path_pts[:, 0], path_pts[:, 1], "--", color="#7f8c8d", lw=1.2,
            zorder=2, label="A* reference")
    ax.plot([world.dock[0]], [world.dock[1]], "*", ms=16, color="#2c3e50", zorder=4)
    ax.plot([world.start[0]], [world.start[1]], "o", ms=8, mfc="none", mec="#2c3e50",
            zorder=4)

    shadow_img = ax.imshow(np.zeros((occl.nx, occl.ny)), origin="lower", extent=extent,
                           cmap=SHADOW_CMAP, interpolation="nearest", zorder=1)
    reach_img = ax.imshow(np.zeros((occl.nx, occl.ny)), origin="lower", extent=extent,
                          cmap=REACH_CMAP, alpha=0.45, interpolation="nearest", zorder=1)
    frontier_plot, = ax.plot([], [], ".", ms=2.0, color="#2c3e50", zorder=2)
    plan_plot, = ax.plot([], [], "-", color=COLORS.get(result["method"], "k"), lw=1.4,
                         alpha=0.8, zorder=5)
    trail_plot, = ax.plot([], [], "-", color="#2c3e50", lw=1.0, alpha=0.6, zorder=2)
    robot_patch = MplCircle((0, 0), world.robot_radius, color=COLORS.get(result["method"], "k"),
                            zorder=6)
    ax.add_patch(robot_patch)
    heading_line, = ax.plot([], [], "-", color="w", lw=1.6, zorder=7)
    target_patches = [MplCircle((0, 0), 0.25, color="#b03a2e", zorder=6)
                      for _ in range(4)]
    for patch in target_patches:
        ax.add_patch(patch)
        patch.set_visible(False)
    track_plots = [ax.plot([], [], "o", mfc="none", mec="#b03a2e", ms=10, zorder=7)[0]
                   for _ in range(4)]
    track_arrows = [ax.annotate("", xy=(0, 0), xytext=(0, 0),
                                arrowprops=dict(arrowstyle="->", color="#b03a2e", lw=1.2))
                    for _ in range(4)]
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
                   fontsize=9, family="monospace",
                   bbox=dict(facecolor="white", alpha=0.85, edgecolor="#7f8c8d"))
    ax.set_title(f"ME4670J  method {result['method']} - {result['method_name']} - "
                 f"{result['scenario']}")
    ax.legend(loc="lower right", fontsize=8)

    trail_x, trail_y = [], []

    def update(i):
        frame = frames[i]
        pose = frame["pose"]
        trail_x.append(float(pose[0]))
        trail_y.append(float(pose[1]))
        trail_plot.set_data(trail_x, trail_y)

        if frame["shadow"] is not None:
            shadow_img.set_data(frame["shadow"].astype(float).T)
        if frame["reach"] is not None:
            reach_img.set_data(frame["reach"].astype(float).T)
        if frame["frontier"] is not None:
            fi, fj = np.nonzero(frame["frontier"])
            frontier_plot.set_data((fi + 0.5) * res, (fj + 0.5) * res)

        if frame["plan"] is not None:
            plan_plot.set_data(frame["plan"][0], frame["plan"][1])
        robot_patch.center = (float(pose[0]), float(pose[1]))
        heading_line.set_data([pose[0], pose[0] + 0.3 * np.cos(pose[2])],
                              [pose[1], pose[1] + 0.3 * np.sin(pose[2])])

        circles = frame["circles"]
        for j, patch in enumerate(target_patches):
            if j < len(circles):
                patch.center = (circles[j][0], circles[j][1])
                patch.set_radius(circles[j][2])
                patch.set_visible(True)
            else:
                patch.set_visible(False)
        tracks = frame["tracks"]
        for j in range(len(track_plots)):
            if j < len(tracks):
                x, y, vx, vy = tracks[j]
                track_plots[j].set_data([x], [y])
                track_arrows[j].xy = (x + vx * 0.8, y + vy * 0.8)
                track_arrows[j].set_position((x, y))
                track_arrows[j].set_visible(True)
            else:
                track_plots[j].set_data([], [])
                track_arrows[j].set_visible(False)

        info.set_text(f"t = {frame['t']:5.1f} s\n"
                      f"v = {frame['u'][0]:+.2f} m/s\n"
                      f"w = {frame['u'][1]:+.2f} rad/s\n"
                      f"v_cap = {frame['v_cap']:.2f} m/s\n"
                      f"tracks = {len(tracks)}")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps,
                                   blit=False)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
