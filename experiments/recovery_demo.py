"""Render a 60-second side-by-side replay from the held-out matrix."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
import numpy as np

from experiments.lab_benchmark import LANE, experiment
from experiments.lab_report import time_score
from experiments.recovery_benchmark import evaluate
from experiments.recovery_matrix import METHODS
from planning.recoverability import JunctionRecoveryFilter
from simulation.dynamic_obstacle import TargetSet
from simulation.lidar import Lidar
from simulation.robot import Robot
from simulation.world import World


def select(rows, baseline, comparison):
    pairs = {}
    for row in rows:
        if row["regime"] != "clear" and row["strategy"] in (baseline, comparison):
            pairs.setdefault(tuple(row["key"][:3]), {})[row["strategy"]] = row
    pairs = [(paired[baseline], paired[comparison]) for paired in pairs.values()
             if set(paired) == {baseline, comparison}]
    gains = [(a, b) for a, b in pairs if not a["safe_dock"] and b["safe_dock"]]
    losses = [(a, b) for a, b in pairs if a["safe_dock"] and not b["safe_dock"]]
    changed = [(a, b) for a, b in pairs if abs(time_score(a) - time_score(b)) >= .2]
    options = (losses if len(losses) > len(gains) else gains) or changed or pairs
    options.sort(key=lambda pair: time_score(pair[1]) - time_score(pair[0]))
    return options[len(options) // 2]


def replay(pair, timings):
    paths = []
    for row in pair:
        scenario, near, entry, _ = experiment(
            row["layout"], row["traffic"], row["seed"], pedestrian_speed=row["pedestrian_speed"],
            pedestrian_delay=row["pedestrian_delay"])
        check, log = evaluate((
            row["layout"], row["traffic"], row["seed"], row["pedestrian_speed"],
            row["pedestrian_delay"], row["bay_offset"], *METHODS[row["strategy"]]))
        assert check["safe_dock"] == row["safe_dock"] and abs(check["time"] - row["time"]) < .11
        timings.append({"key": row["key"], "cycle_p95_ms": check["cycle_p95_ms"],
                        "cycle_miss_rate": check["cycle_miss_rate"], "status": check["status"]})
        paths.append((row, log, scenario, near, entry))
    return paths


def audit_history(path):
    """Replay identical poses and scans through the two frontier estimators."""
    row, log, scenario, near, entry = path
    cfg = scenario.config()
    robot = Robot(cfg["robot"])
    world = World(cfg["map"], robot_radius=robot.radius, target_radius=cfg["robot"]["target_radius"])
    lidar = Lidar(cfg["perception"]["lidar"], world)
    target = TargetSet.from_specs(scenario.targets, world.target_radius)
    rng = np.random.default_rng(row["seed"])
    bay = (near - .9 + row["bay_offset"], 3.2)
    snapshot = JunctionRecoveryFilter(robot, world, entry, LANE, bay, use_history=True)
    history = JunctionRecoveryFilter(robot, world, entry, LANE, bay, use_history=True)
    active = reduced = mask_reduced = 0
    for step in log:
        state = np.asarray([step["x"], step["y"], step["th"]])
        scan = lidar.scan(state, target.circles(step["t"]), rng=rng)
        if (step["mode"] not in ("approach", "pass", "retreat")
                or abs(state[0] - entry) > 5 or abs(state[1] - LANE) > 1.6):
            history.possible_centers = None
            continue
        snapshot.possible_centers = None
        a, b = snapshot.hidden_front(state, scan), history.hidden_front(state, scan)
        active += 1
        reduced += int(a is not None and (b is None or b < a - 1e-8))
        mask_reduced += int(np.any(snapshot.possible_centers & ~history.possible_centers))
    return {"key": row["key"], "active_frames": active, "mask_pruned_frames": mask_reduced,
            "earliest_hidden_front_retracted_frames": reduced}


def add_map(ax, scenario, entry, bay, name, color):
    ax.set(xlim=(entry - 6.4, entry + 2.9), ylim=(2.02, 6.45), aspect="equal", title=name)
    ax.set_xticks([])
    ax.set_yticks([])
    for ax_spine in ax.spines.values():
        ax_spine.set_visible(False)
    ax.set_facecolor("#f3f6fa")
    for a, b, c, d in scenario.walls:
        ax.add_patch(Rectangle((a, b), c - a, d - b, facecolor="#cbd4e0",
                               edgecolor="#98a5b4", lw=.8))
    ax.plot([entry - 6.4, entry + 2.9], [LANE, LANE], "--", color="#aabbca", lw=.8)
    ax.text(entry, 2.55, "Side entrance", ha="center", color="#52617a", fontsize=9)
    ax.add_patch(Circle((bay, 3.2), .24, facecolor="#cee9d9", edgecolor="#538568"))
    ax.text(bay, 2.91, "Refuge", ha="center", va="top", color="#486658", fontsize=8)
    robot = Circle((0, 0), .17, color=color, zorder=8)
    person = Circle((0, 0), .25, color="#c36c3d", zorder=7)
    ax.add_patch(robot)
    ax.add_patch(person)
    trail, = ax.plot([], [], lw=1.6, color=color, alpha=.68)
    status = ax.text(.02, .97, "", transform=ax.transAxes, va="top", fontsize=10,
                     color="#192c45", bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88})
    return robot, person, trail, status


def render(clips, out):
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    header = fig.text(.5, .91, "", ha="center", fontsize=24, weight="bold", color="#14253a")
    detail = fig.text(.5, .82, "", ha="center", fontsize=12, color="#52617a")
    footer = fig.text(.5, .11, "", ha="center", fontsize=11, color="#52617a")
    ax = [fig.add_axes([.055, .22, .42, .51]), fig.add_axes([.525, .22, .42, .51])]
    panels = []
    fps = 12
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", bitrate=2200,
                                    extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    titles = {"rule": "Rule trigger", "snapshot": "Snapshot reachability", "history": "Historical reachability"}
    with writer.saving(fig, str(out), dpi=100):
        for a in ax:
            a.set_visible(False)
        header.set_text("Indoor docking at a blind junction")
        detail.set_text("Two matched simulation replays · one controlled change per comparison")
        footer.set_text("Blue/green: robot   |   Orange: pedestrian   |   Green circle: refuge")
        for _ in range(4 * fps):
            writer.grab_frame()
        for j, clip in enumerate(clips):
            panels.clear()
            for k, (row, log, scene, near, entry) in enumerate(clip):
                axis = ax[k]
                axis.clear()
                axis.set_visible(True)
                bay = near - .9 + row["bay_offset"]
                artists = add_map(axis, scene, entry, bay, titles[row["strategy"]],
                                  ("#2862a6", "#178366")[k])
                targets = TargetSet.from_specs(scene.targets, .25)
                panels.append((row, log, targets, artists))
            header.set_text(("01   Rule trigger vs. recovery check", "02   Current scan vs. scan history")[j])
            example = clip[0][0]
            detail.set_text(f"{example['layout'].title()} layout · held-out seed {example['seed']} · "
                            f"pedestrian {example['pedestrian_speed']:.2f} m/s")
            anchors = [
                (next((r["t"] for r in log if r["mode"] == "retreat"), row["time"]), row["time"])
                for row, log, _, _, _ in clip
            ]
            start = max(8.0, min(a[0] for a in anchors) - 3.5)
            end = min(47.0, max(start + 12.0, min(max(a[1] for a in anchors), start + 24.0)))
            for index in range(24 * fps):
                stamp = start + (end - start) * min(1., index / (22 * fps))
                for row, log, targets, (agent, person, trail, status) in panels:
                    i = min(len(log) - 1, int(round(stamp / .1)))
                    step = log[i]
                    agent.center = (step["x"], step["y"])
                    trail.set_data([q["x"] for q in log[max(0, i - 45):i + 1]],
                                   [q["y"] for q in log[max(0, i - 45):i + 1]])
                    circles = targets.circles(step["t"])
                    person.set_visible(bool(circles))
                    if circles:
                        person.center = (circles[0].x, circles[0].y)
                    gate = step["recovery_action"] or "rule only"
                    status.set_text(f"{step['mode'] or ''}  ·  {step['applied_v']:+.2f} m/s\n"
                                    f"{gate.replace('_', ' ')}")
                footer.set_text(f"Replay t = {stamp:04.1f} s   ·   Shared scenario and noise")
                writer.grab_frame()
        for a in ax:
            a.set_visible(False)
        header.set_text("Recorded outcomes")
        labels = []
        for j, clip in enumerate(clips, 1):
            values = []
            for row, *_ in clip:
                result = ("docked" if row["safe_dock"] else
                          "contact" if row["footprint_contact_s"] is not None or row["status"] == "collision"
                          else row["status"])
                values.append(f"{titles[row['strategy']]}: {result}, {row['time']:.1f} s")
            labels.append(f"{j}.  " + "   |   ".join(values))
        detail.set_position((.5, .62))
        detail.set_text("\n\n".join(labels))
        footer.set_text("Case replays illustrate behavior. The full paired matrix measures performance.")
        for _ in range(8 * fps):
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--timing-out", type=Path)
    p.add_argument("--history-audit-out", type=Path)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines()]
    timings = []
    clips = [replay(select(rows, "rule", "snapshot"), timings),
             replay(select(rows, "snapshot", "history"), timings)]
    if args.timing_out:
        args.timing_out.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    if args.history_audit_out:
        audit = [audit_history(path) for path in clips[1]]
        args.history_audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    render(clips, args.out)
