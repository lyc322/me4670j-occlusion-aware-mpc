"""Phase 6: the same controller, driven by 3D range measurements.

The 2D stack ray-casts an analytic rectangle map.  Here the same map is built as
extruded 3D geometry in MuJoCo, every LiDAR channel is cast in 3D with
``mj_ray``, and :class:`simulation.mujoco_lidar.MuJoCoLidar` hands the result to
the unchanged tracker / MPC / risk model.

Three things are reported:

1. **Sensor equivalence.** 3D ranges against the 2D ray caster at a spread of
   poses, with and without a dynamic circle.  If these do not agree, the 3D
   result means nothing.
2. **Closed loop.** A/B/C on three scenarios, run twice: 2D sensing and 3D
   sensing, same seed.
3. **A frame.** Four chase-camera pictures of the 3D scene.

    python experiments/phase6_3d.py            # needs mujoco (requirements-3d.txt)
    python experiments/phase6_3d.py --no-render

Honest scope: the *motion* is still the planar differential-drive model. This is
3D geometry and 3D sensing, not 3D contact dynamics.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from experiments import scenarios
from simulation.mujoco_lidar import MuJoCoLidar
from simulation.mujoco_scene import MuJoCoScene
from simulation.simulator import ClosedLoopSimulator
from simulation.world import Circle


def markdown_table(rows, columns, digits=3):
    """Small local table renderer; ``columns`` is [(key, header), ...]."""
    header = "| " + " | ".join(h for _, h in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if isinstance(value, float):
                cells.append(f"{value:.{digits}f}")
            else:
                cells.append("-" if value is None else str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *body])

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
SCENARIO_NAMES = ("static_map", "crossing", "corner")
METHODS = ("A", "B", "C")


def sensor_equivalence(scenario_name: str = "corner", n_poses: int = 6):
    """Compare MuJoCo 3D ranges against the 2D ray caster."""
    sim = ClosedLoopSimulator(scenarios.get(scenario_name), method="C", seed=0)
    lidar_3d = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                           sim.cfg["robot"]["robot_radius"])
    points = np.asarray(sim.path.points, dtype=float)
    idx = np.linspace(0, len(points) - 1, n_poses).astype(int)
    rows = []
    for k in idx:
        nxt = points[min(k + 1, len(points) - 1)]
        heading = float(np.arctan2(nxt[1] - points[k][1], nxt[0] - points[k][0]))
        pose = np.array([points[k][0], points[k][1], heading])
        r2 = sim.lidar.scan(pose)["ranges"]
        r3 = lidar_3d.scan(pose)["ranges"]
        diff = np.abs(r2 - r3)
        # and once with a target in front of the sensor
        ahead = pose[:2] + 1.2 * np.array([np.cos(heading), np.sin(heading)])
        circle = Circle(x=float(ahead[0]), y=float(ahead[1]), radius=0.25)
        r2c = sim.lidar.scan(pose, obstacles=(circle,))["ranges"]
        r3c = lidar_3d.scan(pose, obstacles=(circle,))["ranges"]
        diffc = np.abs(r2c - r3c)
        rows.append({
            "pose": f"({pose[0]:.2f}, {pose[1]:.2f}, {np.degrees(heading):.0f} deg)",
            "rays": int(len(r2)),
            "max_diff_m": float(diff.max()),
            "mean_diff_m": float(diff.mean()),
            "max_diff_with_target_m": float(diffc.max()),
        })
    return rows


def closed_loop(scenario_name: str, method: str, use_3d: bool, seed: int = 0):
    sim = ClosedLoopSimulator(scenarios.get(scenario_name), method=method, seed=seed)
    if use_3d:
        sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                                sim.cfg["robot"]["robot_radius"])
    return sim, sim.run()


def compare_closed_loop(seed: int = 0):
    rows = []
    for scenario_name in SCENARIO_NAMES:
        for method in METHODS:
            _, base = closed_loop(scenario_name, method, use_3d=False, seed=seed)
            _, three = closed_loop(scenario_name, method, use_3d=True, seed=seed)
            rows.append({
                "scenario": scenario_name,
                "method": method,
                "status_2d": base["status"],
                "status_3d": three["status"],
                "time_2d_s": round(base["time"], 2),
                "time_3d_s": round(three["time"], 2),
                "clear_2d_m": round(base["min_clear_target"], 3),
                "clear_3d_m": round(three["min_clear_target"], 3),
                "pos_err_2d_cm": round(base["final_pos_err"] * 100.0, 2),
                "pos_err_3d_cm": round(three["final_pos_err"] * 100.0, 2),
                "max_clear_diff_m": round(abs(base["min_clear_target"]
                                              - three["min_clear_target"]), 3),
            })
            print(f"  {scenario_name:10s} {method}  2D {base['status']:9s} "
                  f"{base['time']:6.2f}s clear {base['min_clear_target']:6.3f} | "
                  f"3D {three['status']:9s} {three['time']:6.2f}s "
                  f"clear {three['min_clear_target']:6.3f}")
    return rows


def render_frames(scenario_name: str = "corner", out_path: pathlib.Path | None = None):
    """Four chase-camera frames along a 3D run, as a 2x2 montage."""
    from PIL import Image, ImageDraw

    sim = ClosedLoopSimulator(scenarios.get(scenario_name), method="C", seed=0)
    sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                            sim.cfg["robot"]["robot_radius"])
    scene = sim.lidar.scene
    result = sim.run()
    log = result["log"]
    if len(log) < 4:
        return None
    picks = [0, len(log) // 3, 2 * len(log) // 3, len(log) - 1]
    tiles = []
    for i in picks:
        entry = log[i]
        pose = np.array([entry["x"], entry["y"], entry["th"]])
        circles = ()
        for truth in sim.targets.truth(entry["t"]):
            circles = (Circle(x=float(truth["pos"][0]), y=float(truth["pos"][1]),
                              radius=0.25),)
            break
        scene.set_circles(circles)
        frame = scene.render(pose, width=640, height=400)
        if frame is None:
            return None
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, 640, 22], fill=(255, 255, 255))
        draw.text((6, 5), f"{scenario_name} - t = {entry['t']:.1f} s, "
                          f"pose ({entry['x']:.1f}, {entry['y']:.1f})", fill=(20, 20, 20))
        tiles.append(image)
    width, height = tiles[0].size
    montage = Image.new("RGB", (width * 2, height * 2), (255, 255, 255))
    for i, tile in enumerate(tiles):
        montage.paste(tile, ((i % 2) * width, (i // 2) * height))
    out_path = out_path or (RESULTS / "fig_3d_scene.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    montage.save(out_path)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="3D sensing on the validated stack")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    print("== sensor equivalence: MuJoCo 3D rays vs the 2D ray caster")
    equivalence = sensor_equivalence()
    print(markdown_table(equivalence, columns=[
        ("pose", "pose"), ("rays", "rays"), ("max_diff_m", "max |dr| [m]"),
        ("mean_diff_m", "mean |dr| [m]"),
        ("max_diff_with_target_m", "max |dr| with target [m]"),
    ]))

    print("== closed loop, 2D sensing vs 3D sensing")
    comparison = compare_closed_loop(seed=args.seed)

    payload = {"sensor_equivalence": equivalence, "closed_loop": comparison}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "phase6_3d.json").write_text(json.dumps(payload, indent=2),
                                            encoding="utf-8")

    figure = None
    if not args.no_render:
        figure = render_frames(out_path=RESULTS / "fig_3d_scene.png")
        print(f"  figure: {'written' if figure else 'no GL context, skipped'}")

    equivalence_table = markdown_table(equivalence, columns=[
        ("pose", "pose"), ("rays", "rays"), ("max_diff_m", "max |dr| [m]"),
        ("mean_diff_m", "mean |dr| [m]"),
        ("max_diff_with_target_m", "max |dr| with target [m]"),
    ])
    comparison_table = markdown_table(comparison, columns=[
        ("scenario", "scenario"), ("method", "method"),
        ("status_2d", "2D status"), ("status_3d", "3D status"),
        ("time_2d_s", "2D time [s]"), ("time_3d_s", "3D time [s]"),
        ("clear_2d_m", "2D clearance [m]"), ("clear_3d_m", "3D clearance [m]"),
        ("pos_err_3d_cm", "3D pos err [cm]"),
    ])
    worst = max(row["max_diff_m"] for row in equivalence)
    worst_target = max(row["max_diff_with_target_m"] for row in equivalence)
    status_mismatch = [row for row in comparison if row["status_2d"] != row["status_3d"]]
    (RESULTS / "phase6_3d.md").write_text(
        "# Phase 6 - 3D sensing on the validated controller\n\n"
        "Same map, same controller, same seed; the only change is that the LiDAR\n"
        "measures in a 3D MuJoCo scene instead of the analytic 2D map.\n"
        "Motion stays planar: this is 3D geometry and 3D sensing, not 3D contact\n"
        "dynamics.\n\n"
        "## Sensor equivalence\n\n" + equivalence_table
        + f"\nWorst disagreement: **{worst * 100:.2f} cm** without a target, "
          f"**{worst_target * 100:.2f} cm** with one in view.\n\n"
        "## Closed loop\n\n" + comparison_table
        + f"\nStatus changes between 2D and 3D: **{len(status_mismatch)}**"
          + ("" if not status_mismatch else
             " (" + ", ".join(f"{r['scenario']}/{r['method']}" for r in status_mismatch) + ")")
        + "\n\nFigure: `results/fig_3d_scene.png`.\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'phase6_3d.json'}")
    print(f"wrote {RESULTS / 'phase6_3d.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
