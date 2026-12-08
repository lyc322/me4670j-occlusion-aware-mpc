"""What a constant-velocity predictor costs on targets that change speed.

The benchmark's targets are mostly constant-speed, which flatters a
constant-velocity Kalman rollout.  The repository supports variable-speed targets
(``target(..., speeds=[...], accel=..., pause=...)``); this script measures what
that does to the prediction, rather than assuming.

For each scenario it runs method B with frame recording and, at every step where a
track exists, compares two predictions of where the target will be ``HORIZON``
seconds later:

* the controller's rollout, ``pos + vel * HORIZON``;
* the trivial baseline, "it stays where it is".

Two design choices make the number mean what it claims (both were added after a
first version of this study, see ``MERGE_NOTES.md``):

* the ``speed_up`` scenario is tuned so that the acceleration actually happens
  *inside* the episode - the first version crawled for 21 s and the robot docked
  after 18 s, so the "accelerating" case was never measured;
* samples where the target is **not visible** from the robot are reported
  separately.  There the Kalman filter is coasting with no measurements and its
  error says nothing about prediction under acceleration; it is really the cost
  of driving blind.

    python -m experiments.prediction_under_acceleration
    python -m experiments.prediction_under_acceleration --3d     # measure on 3D ranges

Outputs ``results/prediction_under_acceleration.{json,md,png}``.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from experiments import scenarios
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
HORIZON = 2.0          # s, the MPC look-ahead used by methods B and C
METHODS = ("A", "B", "C")
SETTLE = 0.6           # s, drop the first samples of a track (KF initialisation)


def markdown_table(rows, columns, digits=2):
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


def variable_speed_scenarios():
    """Four targets on the same lane: constant, accelerating, braking, stopping.

    The lane is the one ``scenarios.blind_wall1`` uses - it rounds the wall tip into
    the robot's path, so every variant produces a real encounter and the four runs
    are comparable.  ``speed_up`` starts at 0.30 m/s so that the 0.30 -> 0.85 jump
    happens around t = 8 s, while the robot is still driving (episode ~18 s).
    """
    lane = [[2.4, 5.2], [3.1, 3.5], [3.6, 2.65], [5.0, 3.10], [6.2, 2.8]]
    out = []

    sc = scenarios.Scenario(name="const_speed",
                            description="reference: the same lane at a fixed 0.50 m/s")
    sc.targets = [scenarios.target(lane, speed=0.50, mode="stop", delay=3.0,
                                   name="const", speeds=[0.50] * 4)]
    out.append(sc)

    sc = scenarios.Scenario(name="speed_up",
                            description="target creeps at 0.30 m/s, then accelerates to 0.85")
    sc.targets = [scenarios.target(lane, speed=0.30, mode="stop", delay=3.0,
                                   name="speed_up", speeds=[0.30, 0.85, 0.85, 0.85],
                                   accel=0.60)]
    out.append(sc)

    sc = scenarios.Scenario(name="brake_down",
                            description="target approaches fast then brakes to a crawl")
    sc.targets = [scenarios.target(lane, speed=0.80, mode="stop", delay=3.0,
                                   name="brake_down", speeds=[0.85, 0.85, 0.08, 0.08],
                                   accel=0.60)]
    out.append(sc)

    sc = scenarios.Scenario(name="stop_in_path",
                            description="target stops for 2 s at every waypoint on the lane")
    sc.targets = [scenarios.target(lane, speed=0.55, mode="stop", delay=3.0,
                                   name="stop_in_path", speeds=[0.55] * 4, pause=2.0)]
    out.append(sc)
    return out


def truth_state(sim, t, dt=0.05):
    """Target states at time ``t`` with velocities."""
    before = {row["name"]: np.asarray(row["pos"], float)
              for row in sim.targets.truth(t - dt)}
    after = {row["name"]: np.asarray(row["pos"], float)
             for row in sim.targets.truth(t + dt)}
    out = []
    for row in sim.targets.truth(t):
        name = row["name"]
        pos = np.asarray(row["pos"], dtype=float)
        vel = row.get("vel")
        if vel is None and name in before and name in after:
            vel = (after[name] - before[name]) / (2.0 * dt)
        out.append({"name": name, "pos": pos,
                    "vel": np.zeros(2) if vel is None else np.asarray(vel, dtype=float)})
    return out


def is_visible(sim, robot_xy, target_xy, target_radius):
    """Would the LiDAR see the target from this pose?  Range + static occlusion."""
    robot_xy = np.asarray(robot_xy, float)
    target_xy = np.asarray(target_xy, float)
    delta = target_xy - robot_xy
    distance = float(np.linalg.norm(delta))
    max_range = float(getattr(sim.lidar, "max_range", 3.0))
    if distance > max_range - 0.02 or distance < 1e-6:
        return False
    u = delta / distance
    # the near wall of a target standing next to a wall is fine; only the free space
    # between the two matters, so stop one target radius before the centre
    limit = max(distance - float(target_radius) - 0.02, 0.05)
    for step in np.arange(0.05, limit, 0.02):
        if not sim.world.is_static_free(robot_xy + u * step, 0.0):
            return False
    return True


def measure(scenario, use_3d=False, seed=0):
    sim = ClosedLoopSimulator(scenario, method="B", seed=seed, record=True)
    if use_3d:
        from simulation.mujoco_lidar import MuJoCoLidar
        sim.lidar = MuJoCoLidar(sim.cfg["perception"]["lidar"], sim.world,
                                sim.cfg["robot"]["robot_radius"])
    result = sim.run()
    rows = []
    first_seen = {}
    for frame in result.get("frames", []):
        tracks = np.asarray(frame["tracks"], dtype=float).reshape(-1, 4)
        if not len(tracks):
            continue
        t = float(frame["t"])
        now = truth_state(sim, t)
        future = {row["name"]: row["pos"] for row in truth_state(sim, t + HORIZON)}
        pose = np.asarray(frame["pose"], float)
        for track in tracks:
            pos, vel = track[:2], track[2:]
            if not now:
                continue
            nearest = min(now, key=lambda row: float(np.linalg.norm(row["pos"] - pos)))
            if float(np.linalg.norm(nearest["pos"] - pos)) > 0.6:
                continue
            name = nearest["name"]
            if name not in future:
                continue
            first_seen.setdefault(name, t)
            if t - first_seen[name] < SETTLE:      # skip the filter transient
                continue
            rows.append({
                "t": t,
                "name": name,
                "observed": bool(is_visible(sim, pose[:2], nearest["pos"],
                                            sim.cfg["robot"]["target_radius"])),
                "speed_truth": float(np.linalg.norm(nearest["vel"])),
                "speed_est": float(np.linalg.norm(vel)),
                "pred_error": float(np.linalg.norm(pos + vel * HORIZON - future[name])),
                "frozen_error": float(np.linalg.norm(pos - future[name])),
            })
    return rows, result


def _stats(rows):
    pred = np.array([r["pred_error"] for r in rows])
    frozen = np.array([r["frozen_error"] for r in rows])
    speed_truth = np.array([r["speed_truth"] for r in rows])
    speed_est = np.array([r["speed_est"] for r in rows])
    return {
        "samples": len(rows),
        "speed_rmse_mps": round(float(np.sqrt(np.mean((speed_est - speed_truth) ** 2))), 3),
        "pred_mean_cm": round(float(pred.mean()) * 100, 2),
        "pred_median_cm": round(float(np.median(pred)) * 100, 2),
        "pred_p95_cm": round(float(np.percentile(pred, 95)) * 100, 2),
        "frozen_mean_cm": round(float(frozen.mean()) * 100, 2),
        "gain_vs_frozen": round(float(frozen.mean() / max(pred.mean(), 1e-6)), 2),
    }


def summarise(rows):
    """All samples, plus the split that the claim actually needs."""
    if not rows:
        return {}
    out = _stats(rows)
    observed = [r for r in rows if r["observed"]]
    occluded = [r for r in rows if not r["observed"]]
    out["observed_share"] = round(len(observed) / len(rows), 2)
    for tag, subset in (("vis", observed), ("occ", occluded)):
        if subset:
            s = _stats(subset)
            for key, value in s.items():
                out[f"{key}_{tag}"] = value
        else:
            out[f"samples_{tag}"] = 0
    return out


def closed_loop(scenario, phases=(0.0, 2.0, 4.0)):
    """A/B/C over several encounter phases, because one phase can miss the target."""
    rows = []
    for method in METHODS:
        outcomes = []
        for phase in phases:
            sim = ClosedLoopSimulator(scenario.with_phase(phase), method=method, seed=0)
            outcomes.append(sim.run())
        rows.append({
            "scenario": scenario.name,
            "method": method,
            "trials": len(outcomes),
            "docked": int(sum(1 for r in outcomes if r["success"])),
            "collisions": int(sum(1 for r in outcomes if r["collisions"])),
            "worst_clearance_m": round(min(r["min_clear_target"] for r in outcomes), 3),
            "mean_time_s": round(float(np.mean([r["time"] for r in outcomes])), 2),
        })
    return rows


def plot(scenario_name, rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        return None
    t = np.array([r["t"] for r in rows])
    truth = np.array([r["speed_truth"] for r in rows])
    est = np.array([r["speed_est"] for r in rows])
    pred = np.array([r["pred_error"] for r in rows]) * 100
    frozen = np.array([r["frozen_error"] for r in rows]) * 100
    occluded = np.array([not r["observed"] for r in rows])
    changing = np.abs(np.gradient(truth, t)) > 0.02

    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.4), sharex=True)
    ax = axes[0]
    ax.plot(t, truth, lw=2.2, color="#1f6feb", label="target speed (truth)")
    ax.plot(t, est, lw=1.6, ls="--", color="#bf3989", label="Kalman speed estimate")
    ax.fill_between(t, 0, max(truth.max(), est.max()) * 1.1, where=changing,
                    color="#cf222e", alpha=0.10, label="speed is changing")
    ax.fill_between(t, 0, max(truth.max(), est.max()) * 1.1, where=occluded,
                    color="#57606a", alpha=0.12, label="target not visible (coasting)")
    ax.set_ylabel("speed (m/s)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_title(f"{scenario_name}: Kalman velocity lags a changing speed", fontsize=10)

    ax = axes[1]
    ax.plot(t, pred, lw=1.8, color="#bf3989",
            label=f"constant-velocity prediction, {HORIZON:.0f} s ahead")
    ax.plot(t, frozen, lw=1.4, ls=":", color="#57606a",
            label="'it stays where it is' baseline")
    ax.fill_between(t, 0, max(pred.max(), frozen.max()) * 1.05, where=changing,
                    color="#cf222e", alpha=0.10)
    ax.fill_between(t, 0, max(pred.max(), frozen.max()) * 1.05, where=occluded,
                    color="#57606a", alpha=0.12)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("prediction error (cm)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="prediction cost on variable-speed targets")
    parser.add_argument("--3d", dest="use_3d", action="store_true",
                        help="measure on 3D MuJoCo ranges (needs requirements-3d.txt)")
    args = parser.parse_args(argv)

    scenarios_to_run = variable_speed_scenarios()

    summary = []
    for scenario in scenarios_to_run:
        problems = scenario.validate()
        if problems:
            print(f"  {scenario.name}: {len(problems)} waypoint warnings, first: {problems[0]}")
        rows, result = measure(scenario, use_3d=args.use_3d)
        stats = summarise(rows)
        stats["scenario"] = scenario.name
        stats["kind"] = "constant speed" if scenario.name == "const_speed" else "variable speed"
        stats["status"] = result["status"]
        stats["min_clear_m"] = round(result["min_clear_target"], 3)
        summary.append(stats)
        print(f"  {scenario.name:14s} samples={stats['samples']:4d} "
              f"(vis {stats.get('samples_vis', 0):3d} / occ {stats.get('samples_occ', 0):3d})  "
              f"RMSE {stats['speed_rmse_mps']:.3f} m/s  "
              f"const-vel {stats['pred_mean_cm']:6.2f} cm  "
              f"frozen {stats['frozen_mean_cm']:6.2f} cm  gain x{stats['gain_vs_frozen']:4.2f}  "
              f"[visible only: {stats.get('pred_mean_cm_vis', float('nan')):6.2f} vs "
              f"{stats.get('frozen_mean_cm_vis', float('nan')):6.2f} cm, "
              f"gain x{stats.get('gain_vs_frozen_vis', float('nan')):4.2f}]  "
              f"status {result['status']}", flush=True)
        if scenario.name == "speed_up":
            plot(scenario.name, rows, RESULTS / "fig_prediction_acceleration.png")

    loop_rows = []
    for scenario in scenarios_to_run:
        loop_rows.extend(closed_loop(scenario))

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "prediction_under_acceleration.json").write_text(
        json.dumps({"prediction": summary, "closed_loop": loop_rows, "settle_s": SETTLE},
                   indent=2, ensure_ascii=False),
        encoding="utf-8")

    all_table = markdown_table(summary, columns=[
        ("scenario", "scenario"), ("kind", "target"), ("samples", "samples"),
        ("observed_share", "visible share"),
        ("speed_rmse_mps", "speed RMSE [m/s]"),
        ("pred_mean_cm", "const-vel mean [cm]"), ("pred_p95_cm", "p95 [cm]"),
        ("frozen_mean_cm", "frozen mean [cm]"), ("gain_vs_frozen", "gain x"),
    ])
    vis_table = markdown_table(summary, columns=[
        ("scenario", "scenario"), ("samples_vis", "visible samples"),
        ("speed_rmse_mps_vis", "speed RMSE [m/s]"),
        ("pred_mean_cm_vis", "const-vel mean [cm]"), ("pred_median_cm_vis", "median [cm]"),
        ("pred_p95_cm_vis", "p95 [cm]"),
        ("frozen_mean_cm_vis", "frozen mean [cm]"), ("gain_vs_frozen_vis", "gain x"),
    ])
    occ_table = markdown_table(summary, columns=[
        ("scenario", "scenario"), ("samples_occ", "occluded samples"),
        ("pred_mean_cm_occ", "const-vel mean [cm]"),
        ("frozen_mean_cm_occ", "frozen mean [cm]"), ("gain_vs_frozen_occ", "gain x"),
    ])
    loop_table = markdown_table(loop_rows, columns=[
        ("scenario", "scenario"), ("method", "method"), ("trials", "phases"),
        ("docked", "docked"), ("collisions", "collisions"),
        ("worst_clearance_m", "worst clearance [m]"),
        ("mean_time_s", "mean time [s]"),
    ])
    (RESULTS / "prediction_under_acceleration.md").write_text(
        "# Prediction cost on variable-speed targets\n\n"
        f"Method B's {HORIZON:.0f} s constant-velocity rollout against the truth, on targets\n"
        "that change speed, with a constant-speed scenario measured the same way as a\n"
        "reference.  The first `0.6 s` of every track is dropped (Kalman initialisation),\n"
        "and samples are split by whether the target is actually **visible** from the\n"
        "robot: while it is occluded the filter is coasting, so its error measures the cost\n"
        "of driving blind, not the cost of prediction.\n\n"
        "## All samples\n\n" + all_table
        + "\n## Only samples where the target is visible (the prediction claim)\n\n" + vis_table
        + "\n## Only samples where the target is occluded (coasting, not prediction)\n\n" + occ_table
        + "\n## Closed loop on the variable-speed scenarios\n\n" + loop_table
        + "\nFigure: `results/fig_prediction_acceleration.png` (shaded band = target occluded).\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'prediction_under_acceleration.json'}")
    print(f"wrote {RESULTS / 'prediction_under_acceleration.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
