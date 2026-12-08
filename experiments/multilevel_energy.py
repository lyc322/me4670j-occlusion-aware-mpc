"""Multi-level mission: two planning policies, priced in battery watt-hours.

The house has two floors (``simulation/multilevel.py``), each floor is an
ordinary map with its own obstacles and dock, and the floors are joined by a lift.
On every floor the robot can be driven by one of two policies:

* **motion** - shortest route, i.e. what a "get there with the least movement"
  instruction plans;
* **safe**   - the same A* with a clearance term, which pushes the route towards
  the middle of rooms and away from walls.

Both routes are fed to the *same* controller (``PathReference`` injected into
``ClosedLoopSimulator``), the episodes are measured in seconds and watt-hours
using the motor + 18650 cell model in ``simulation/energy.py``, and the lift's
vertical transfer is charged on top.

    python -m experiments.multilevel_energy             # seed 7, two floors
    python -m experiments.multilevel_energy --seed 3 --no-render

Scope, stated up front: each floor is one closed-loop episode. The simulator does
not swap maps mid-run, so the lift is a cost and a time, not a driven leg; a fully
continuous two-floor episode would need the map to change under the controller.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from planning.global_planner import PathReference
from simulation.energy import BatteryPack, DriveModel, trace_energy
from simulation.multilevel import generate_multilevel_house
from simulation.simulator import ClosedLoopSimulator
from simulation.world import World

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
ROBOT_RADIUS = 0.17
RESOLUTION = 0.05
INFLATION = 0.10          # grid keeps the controller some tracking room
SAFE_CLEARANCE = 0.55
# The controller parks a few centimetres short of the end of its reference (the MPC
# terminal cost goes flat near the goal).  Aiming at the middle of the charging pad
# instead of its pose origin puts that parking point inside the acceptance band.
DOCK_AIM_OVERSHOOT = 0.03
drive_model = DriveModel()
NEIGHBOURS = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
              (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]


def grids(world: World):
    """Free mask and clearance field on a regular grid."""
    nx = int(round(world.width / RESOLUTION)) + 1
    ny = int(round(world.height / RESOLUTION)) + 1
    xs = np.arange(nx) * RESOLUTION
    ys = np.arange(ny) * RESOLUTION
    free = np.zeros((ny, nx), dtype=bool)
    clearance = np.zeros((ny, nx), dtype=float)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            point = (x, y)
            free[iy, ix] = world.is_free(point, ROBOT_RADIUS + INFLATION)
            clearance[iy, ix] = max(0.0, world.rect_clearance(point) - ROBOT_RADIUS)
    return free, clearance, xs, ys


def policy_path(level, policy: str, world: World | None = None):
    """A* from the level start to the dock, shaped by the policy's edge cost."""
    world = world or World(level.map_overrides(), ROBOT_RADIUS, 0.25)
    free, clearance, xs, ys = grids(world)
    dock = np.asarray(level.dock, dtype=float)
    pre = dock[:2] - 0.55 * np.array([np.cos(dock[2]), np.sin(dock[2])])
    start = np.asarray(level.start, dtype=float)[:2]

    def to_index(point):
        ix = int(np.clip(round(point[0] / RESOLUTION), 0, len(xs) - 1))
        iy = int(np.clip(round(point[1] / RESOLUTION), 0, len(ys) - 1))
        return iy, ix

    def nearest_free(idx):
        iy, ix = idx
        if free[iy, ix]:
            return idx
        for r in range(1, 40):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    y, x = iy + dy, ix + dx
                    if 0 <= y < len(ys) and 0 <= x < len(xs) and free[y, x]:
                        return y, x
        return None

    start_idx = nearest_free(to_index(start))
    goal_idx = nearest_free(to_index(pre))
    if start_idx is None or goal_idx is None:
        return None, world

    def edge_cost(iy, ix, dy, dx, step):
        base = step * RESOLUTION
        if policy == "safe":
            margin = clearance[iy + dy, ix + dx]
            deficit = max(0.0, SAFE_CLEARANCE - margin) / SAFE_CLEARANCE
            base *= 1.0 + 3.0 * deficit * deficit
        return base

    import heapq
    heap = [(0.0, 0.0, start_idx)]
    cost_so_far = {start_idx: 0.0}
    came = {}
    while heap:
        _, cost, current = heapq.heappop(heap)
        if current == goal_idx:
            break
        if cost > cost_so_far.get(current, np.inf):
            continue
        iy, ix = current
        for dy, dx, step in NEIGHBOURS:
            ny, nx_ = iy + dy, ix + dx
            if not (0 <= ny < len(ys) and 0 <= nx_ < len(xs)) or not free[ny, nx_]:
                continue
            if dy and dx and not (free[iy, nx_] and free[ny, ix]):
                continue
            new_cost = cost + edge_cost(iy, ix, dy, dx, step)
            if new_cost < cost_so_far.get((ny, nx_), np.inf) - 1e-12:
                cost_so_far[(ny, nx_)] = new_cost
                came[(ny, nx_)] = current
                heuristic = np.hypot(ny - goal_idx[0], nx_ - goal_idx[1]) * RESOLUTION
                heapq.heappush(heap, (new_cost + heuristic * (1.0 if policy == "safe" else 0.98),
                                      new_cost, (ny, nx_)))
    if goal_idx not in came and goal_idx != start_idx:
        return None, world
    cells = [goal_idx]
    while cells[-1] != start_idx:
        cells.append(came[cells[-1]])
    cells.reverse()
    points = [start]
    points += [np.array([xs[ix], ys[iy]]) for iy, ix in cells[1:]]
    points.append(pre)
    aim = dock[:2] + DOCK_AIM_OVERSHOOT * np.array([np.cos(dock[2]), np.sin(dock[2])])
    points.append(aim)

    # shortcut with a policy-appropriate clearance requirement
    need = SAFE_CLEARANCE * 0.8 if policy == "safe" else ROBOT_RADIUS + 0.11
    kept = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not world.segment_clear(points[i], points[j], need):
            j -= 1
        kept.append(points[j])
        i = j
    return PathReference(np.asarray(kept, dtype=float), dock=dock, dock_blend=0.45), world


def run_level(house, level_index: int, policy: str, method: str = "C"):
    """Drive one policy's route on one floor and price it.

    Energy and time are measured **to the closest approach to the dock**, not to
    the end of the episode: this controller parks a few centimetres short of the
    end of its reference and then sits there with zero control, so measuring the
    whole 90 s timeout would charge the policy for the controller's terminal
    behaviour.  The episode status is still reported as it is.
    """
    level = house.levels[level_index]
    ref, world = policy_path(level, policy)
    if ref is None:
        return None
    sim = ClosedLoopSimulator(house.scenario(level_index), method=method, seed=0)
    sim.path = ref                       # the policy's route, not the built-in A*
    result = sim.run()
    log = result["log"]
    distance = np.array([row["d_dock"] for row in log], dtype=float)
    best = int(np.argmin(distance)) if len(distance) else 0
    controls = np.array([[row["v"], row["w"]] for row in log[:best + 1]], dtype=float)
    trace = trace_energy(controls, dt=sim.cfg["robot"]["dt"])
    time_to_dock = float(log[best]["t"]) if log else 0.0
    idle_wh = drive_model.idle_watts * time_to_dock / 3600.0
    return {
        "level": level_index,
        "policy": policy,
        "status": result["status"],
        "time_to_dock_s": round(time_to_dock, 2),
        "idle_wh": round(idle_wh, 4),
        "drive_wh": round(max(0.0, trace.energy_wh - idle_wh), 4),
        "episode_time_s": round(result["time"], 2),
        "park_distance_cm": round(float(distance[best]) * 100.0, 2) if len(distance) else 0.0,
        "path_length_m": round(result["path_length"], 2),
        "planned_length_m": round(ref.length, 2),
        "energy_wh": round(trace.energy_wh, 4),
        "soc_used": round(trace.soc_used, 4),
        "peak_w": round(trace.peak_watts, 2),
        "mean_w": round(trace.mean_watts, 2),
        "min_clear_static_m": round(result["min_clear_static"], 3),
        "min_clear_target_m": round(result["min_clear_target"], 3),
        "solve_ms_mean": round(result["solve_ms_mean"], 2),
        "path": ref.points.tolist(),
    }


def plot_routes(house, runs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(house.levels),
                             figsize=(7.2 * len(house.levels), 6.2))
    if len(house.levels) == 1:
        axes = [axes]
    colors = {"motion": "#1f6feb", "safe": "#cf222e"}
    for ax, level in zip(axes, house.levels):
        for xmin, ymin, xmax, ymax in level.walls:
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       facecolor="#4a4f5a", edgecolor="none"))
        for xmin, ymin, xmax, ymax in level.furniture:
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                       facecolor="#8a6b3f", edgecolor="none"))
        for run in [r for r in runs if r and r["level"] == level.index]:
            pts = np.asarray(run["path"], dtype=float)
            ax.plot(pts[:, 0], pts[:, 1], "-", lw=2.0, color=colors[run["policy"]],
                    label=f"{run['policy']}: {run['planned_length_m']:.2f} m, "
                          f"{run['energy_wh']:.4f} Wh")
        ax.plot(level.start[0], level.start[1], "o", ms=10, color="#0969da")
        ax.plot(level.dock[0], level.dock[1], "*", ms=16, color="#cf222e")
        ax.plot(level.lift_xy[0], level.lift_xy[1], "s", ms=12,
                markerfacecolor="none", markeredgecolor="#0b6bcb", label="lift")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set_title(f"level {level.index}, height {level.height:.1f} m", fontsize=10)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_energy(runs, lift_energy, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    done = [r for r in runs if r]
    if not done:
        return None
    labels = [f"L{r['level']}\n{r['policy']}" for r in done]
    energy = [r["energy_wh"] for r in done]
    times = [r["time_to_dock_s"] for r in done]
    clearance = [r["min_clear_static_m"] for r in done]
    colors = ["#1f6feb" if r["policy"] == "motion" else "#cf222e" for r in done]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    for ax, values, title, fmt in zip(
            axes, [energy, times, clearance],
            ["battery energy per floor (Wh)", "completion time (s)",
             "minimum static clearance (m)"],
            ["{:.4f}", "{:.1f}", "{:.3f}"]):
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, fmt.format(value),
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        ax.set_ylim(0, max(values) * 1.25 + 1e-12)
    axes[0].axhline(lift_energy, color="#0b6bcb", ls="--", lw=1.4,
                    label=f"lift transfer {lift_energy:.4f} Wh")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="multi-level energy and policy study")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--floors", type=int, default=2)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(argv)

    house = generate_multilevel_house(args.seed, floors=args.floors)
    drive = DriveModel()
    battery = BatteryPack()
    lift_wh = house.lift.energy_wh(drive)
    print(f"  house seed {args.seed}: {len(house.levels)} floors at heights "
          f"{[round(h, 2) for h in house.heights]} m, lift at {house.lift.xy}, "
          f"lift energy {lift_wh:.4f} Wh")

    runs = []
    for level in house.levels:
        for policy in ("motion", "safe"):
            run = run_level(house, level.index, policy)
            if run is None:
                print(f"  level {level.index} / {policy}: no path")
                continue
            runs.append(run)
            print(f"  level {level.index} / {policy:6s} {run['status']:8s} "
                  f"{run['time_to_dock_s']:6.2f} s  {run['planned_length_m']:5.2f} m  "
                  f"{run['energy_wh']:.4f} Wh  clear {run['min_clear_static_m']:.3f}")

    mission = {}
    for policy in ("motion", "safe"):
        subset = [r for r in runs if r["policy"] == policy]
        if len(subset) == len(house.levels):
            mission[policy] = house.mission_energy_wh(drive, [r["energy_wh"] for r in subset])
            mission[policy]["time_s"] = round(sum(r["time_to_dock_s"] for r in subset)
                                              + house.lift.travel_s, 2)
            print(f"  mission / {policy:6s}: {mission[policy]['total_wh']:.4f} Wh "
                  f"({mission[policy]['lift_wh']:.4f} of it the lift), "
                  f"{mission[policy]['time_s']:.1f} s")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": args.seed,
        "floors": len(house.levels),
        "heights_m": [round(h, 2) for h in house.heights],
        "lift": {"xy": list(house.lift.xy), "travel_s": house.lift.travel_s,
                 "energy_wh": round(lift_wh, 4)},
        "battery": {"capacity_ah": battery.capacity_ah, "energy_wh": battery.energy_wh},
        "drive": {"mass_kg": drive.mass_kg, "idle_watts": drive.idle_watts},
        "runs": [{k: v for k, v in run.items() if k != "path"} for run in runs],
        "mission": mission,
    }
    (RESULTS / "multilevel_energy.json").write_text(json.dumps(payload, indent=2),
                                                   encoding="utf-8")

    figures = []
    if not args.no_render:
        from simulation.multilevel import MultiLevelScene
        scene = MultiLevelScene(house)
        for run in runs:
            scene.set_robot(run["level"], house.levels[run["level"]].start)
        frame = scene.render_overview()
        if frame is not None:
            from PIL import Image
            path = RESULTS / "fig_multilevel_house.png"
            Image.fromarray(frame).save(path)
            figures.append(path)
    route_fig = plot_routes(house, runs, RESULTS / "fig_multilevel_routes.png")
    energy_fig = plot_energy(runs, lift_wh, RESULTS / "fig_multilevel_energy.png")
    figures += [route_fig, energy_fig]

    def table(rows):
        lines = ["| level | policy | status | to dock [s] | parked [cm] | planned [m] | "
                 "energy [Wh] | min clearance [m] |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['level']} | {r['policy']} | {r['status']} | "
                         f"{r['time_to_dock_s']:.2f} | {r['park_distance_cm']:.2f} | "
                         f"{r['planned_length_m']:.2f} | "
                         f"{r['energy_wh']:.4f} | {r['min_clear_static_m']:.3f} |")
        return "\n".join(lines)

    mission_table = "| policy | floors [Wh] | lift [Wh] | mission [Wh] | mission time [s] |\n" \
                    "|---|---|---|---|---|\n" + "\n".join(
        f"| {policy} | {', '.join(f'{e:.4f}' for e in data['floors_wh'])} | "
        f"{data['lift_wh']:.4f} | {data['total_wh']:.4f} | {data['time_s']:.1f} |"
        for policy, data in mission.items())

    (RESULTS / "multilevel_energy.md").write_text(
        "# Multi-level mission: two policies, priced in watt-hours\n\n"
        f"House seed {args.seed}: {len(house.levels)} floors at "
        f"{[round(h, 1) for h in house.heights]} m, joined by a lift "
        f"({house.lift.travel_s:.0f} s, {lift_wh:.4f} Wh per transfer). "
        f"Battery: one 18650 cell, {battery.energy_wh:.1f} Wh.\n\n"
        "`motion` is the shortest route; `safe` is the same A* with a clearance term.\n"
        "Both are driven by the same controller, so the difference is the route.\n\n"
        "## Per floor\n\n" + table(runs)
        + "\n\n## Mission total (both floors plus the lift)\n\n" + mission_table
        + "\n\nFigures: `results/fig_multilevel_house.png` (3D), "
          "`results/fig_multilevel_routes.png`, `results/fig_multilevel_energy.png`.\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'multilevel_energy.json'}")
    print(f"wrote {RESULTS / 'multilevel_energy.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
