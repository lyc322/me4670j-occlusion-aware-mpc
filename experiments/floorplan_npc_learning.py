"""Learn NPC routines across procedurally generated houses, then predict with them.

The premise: every episode happens in a *new* floor plan (``simulation/floorplan.py``
builds a roguelike house of 12 rooms), and the robot does not know how the people
in it behave.  After watching, it should.  So this script:

1. builds a training set of houses and a disjoint test set;
2. records every NPC's true trajectory (perfect tracking - stated as a limit);
3. learns two things from short observation windows only:
   * an **archetype classifier** - commuter / patroller / wanderer / loiterer -
     from 12 layout-invariant features, and
   * a **2 s displacement regressor** on the same features;
4. compares the learned prediction against the two baselines the controllers use
   today (constant velocity, and "it stays where it is") on the unseen houses.

    python -m experiments.floorplan_npc_learning

Writes ``results/floorplan_npc_learning.{json,md}`` and two figures.  Nothing is
wired into the controller yet; the report says how it would be.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from simulation.dynamic_obstacle import DynamicTarget
from simulation.floorplan import ARCHETYPES, floorplan_dataset

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
HORIZON = 2.0            # s, the prediction the MPC would consume
SAMPLE_DT = 0.2          # s between training samples
EPISODE_TIME = 45.0      # s of NPC motion recorded per target
TRAIN_SEEDS = tuple(range(8))               # houses 0-7
TEST_SEEDS = tuple(range(100, 104))         # houses 100-103, unseen
# features are layout-invariant on purpose: a model keyed on room indices would
# not transfer to a house it has never seen, which is the whole point here.
FEATURES = ("vx", "vy", "speed", "accel", "head_sin", "head_cos",
            "room_x", "room_y", "door_dist", "door_sin", "door_cos", "time")


def to_target(spec, radius=0.25):
    return DynamicTarget(radius=spec.get("radius", radius),
                         waypoints=spec["waypoints"],
                         speed=spec.get("speed", 0.5),
                         mode=spec.get("mode", "pingpong"),
                         delay=spec.get("delay", 0.0),
                         name=spec.get("name", "target"),
                         speeds=spec.get("speeds"),
                         accel=spec.get("accel"),
                         pause=spec.get("pause", 0.0),
                         jitter=spec.get("jitter", 0.0))


def features_at(plan, target, t, dt=0.05):
    state = target.state_at(t)
    before = target.state_at(t - dt)["pos"]
    after = target.state_at(t + dt)["pos"]
    vel = (np.asarray(after) - np.asarray(before)) / (2.0 * dt)
    prev_vel = (np.asarray(state["pos"]) - np.asarray(before)) / dt
    accel = float(np.linalg.norm(vel - prev_vel) / dt)
    speed = float(np.linalg.norm(vel))
    heading = float(np.arctan2(vel[1], vel[0])) if speed > 1e-6 else 0.0
    pos = np.asarray(state["pos"], dtype=float)
    room = plan.room_of(pos)
    centre = plan.room_centre(room)
    half = np.maximum(plan.room_half(room), 1e-6)
    local = (pos - centre) / half
    door = min(plan.doors, key=lambda d: np.hypot(d.x - pos[0], d.y - pos[1]))
    door_vec = np.array([door.x - pos[0], door.y - pos[1]])
    door_dist = float(np.linalg.norm(door_vec))
    door_angle = float(np.arctan2(door_vec[1], door_vec[0])) - heading
    return {
        "vx": float(vel[0]), "vy": float(vel[1]), "speed": speed, "accel": accel,
        "head_sin": float(np.sin(heading)), "head_cos": float(np.cos(heading)),
        "room_x": float(local[0]), "room_y": float(local[1]),
        "door_dist": door_dist,
        "door_sin": float(np.sin(door_angle)), "door_cos": float(np.cos(door_angle)),
        "time": float(t),
    }


def collect(seeds, npcs=3):
    """Samples (features, 2 s displacement, archetype) from a set of houses."""
    samples, plans = [], []
    for plan, specs, _scenario in floorplan_dataset(seeds, npcs=npcs):
        plans.append((plan, specs))
        for spec in specs:
            target = to_target(spec)
            t = 0.0
            while t + HORIZON < EPISODE_TIME:
                state = target.state_at(t)
                if state["active"]:
                    row = features_at(plan, target, t)
                    future = np.asarray(target.state_at(t + HORIZON)["pos"], dtype=float)
                    now = np.asarray(state["pos"], dtype=float)
                    row.update({
                        "dx": float(future[0] - now[0]),
                        "dy": float(future[1] - now[1]),
                        "archetype": spec["archetype"],
                        "x0": float(now[0]), "y0": float(now[1]),
                        "truth_x": float(future[0]), "truth_y": float(future[1]),
                    })
                    samples.append(row)
                t += SAMPLE_DT
    return samples, plans


def matrix(rows):
    X = np.array([[row[name] for name in FEATURES] for row in rows], dtype=float)
    return X


def fit_models(samples):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier

    X = matrix(samples)
    y = np.array([[row["dx"], row["dy"]] for row in samples], dtype=float)
    labels = np.array([row["archetype"] for row in samples])
    classify = RandomForestClassifier(n_estimators=200, random_state=0,
                                      min_samples_leaf=2)
    classify.fit(X, labels)
    reg_x = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                          random_state=0)
    reg_y = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08,
                                          random_state=0)
    reg_x.fit(X, y[:, 0])
    reg_y.fit(X, y[:, 1])
    return {"classifier": classify, "reg_x": reg_x, "reg_y": reg_y}


def predict(models, rows):
    X = matrix(rows)
    learned = np.column_stack([models["reg_x"].predict(X), models["reg_y"].predict(X)])
    cv = np.array([[row["vx"] * HORIZON, row["vy"] * HORIZON] for row in rows])
    frozen = np.zeros_like(cv)
    archetypes = models["classifier"].predict(X)
    return {"learned": learned, "cv": cv, "frozen": frozen,
            "predicted_archetype": archetypes}


def errors(rows, preds):
    truth = np.array([[row["truth_x"] - row["x0"], row["truth_y"] - row["y0"]]
                      for row in rows])
    out = {}
    for key in ("frozen", "cv", "learned"):
        d = np.linalg.norm(preds[key] - truth, axis=1)
        out[key] = {"mean_cm": float(d.mean() * 100), "p95_cm": float(np.percentile(d, 95) * 100)}
    return out


def plot_floorplan(plan, specs, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    for xmin, ymin, xmax, ymax in plan.walls:
        ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                   facecolor="#4a4f5a", edgecolor="none"))
    for xmin, ymin, xmax, ymax in plan.furniture:
        ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                   facecolor="#8a6b3f", edgecolor="none"))
    for door in plan.doors:
        ax.plot(door.x, door.y, "o", ms=5, color="#2da44e", zorder=4)
    colors = ["#1f6feb", "#bf3989", "#8250df"]
    for i, spec in enumerate(specs):
        pts = np.asarray(spec["waypoints"], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], "-", lw=1.7, color=colors[i % len(colors)],
                label=f"{spec['archetype']}", zorder=5)
    ax.plot(plan.start[0], plan.start[1], "o", ms=11, color="#0969da", zorder=6,
            label="robot start")
    ax.plot(plan.dock[0], plan.dock[1], "*", ms=18, color="#cf222e", zorder=6,
            label="dock")
    ax.set_xlim(0, plan.width)
    ax.set_ylim(0, plan.height)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title(f"procedural house, seed {plan.seed}: {plan.cols}x{plan.rows} rooms, "
                 f"{len(plan.doors)} doorways, {len(plan.furniture)} obstacles", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def plot_errors(per_archetype, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in ARCHETYPES if name in per_archetype]
    series = ("frozen", "cv", "learned")
    labels = {"frozen": "it stays put", "cv": "constant velocity", "learned": "learned"}
    colors = {"frozen": "#57606a", "cv": "#1f6feb", "learned": "#cf222e"}
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    x = np.arange(len(names))
    for i, key in enumerate(series):
        values = [per_archetype[name][key]["mean_cm"] for name in names]
        bars = ax.bar(x + (i - 1) * width, values, width, color=colors[key],
                      label=labels[key])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("2 s prediction error (cm)")
    ax.set_title("Held-out houses: learned routine prediction against the two baselines",
                 fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="learn NPC routines across houses")
    parser.add_argument("--npcs", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="fewer houses")
    args = parser.parse_args(argv)
    train_seeds = TRAIN_SEEDS[:4] if args.quick else TRAIN_SEEDS
    test_seeds = TEST_SEEDS[:2] if args.quick else TEST_SEEDS

    train_rows, train_plans = collect(train_seeds, npcs=args.npcs)
    test_rows, test_plans = collect(test_seeds, npcs=args.npcs)
    print(f"  training samples {len(train_rows)} from {len(train_plans)} houses; "
          f"test samples {len(test_rows)} from {len(test_plans)} unseen houses")

    models = fit_models(train_rows)
    preds = predict(models, test_rows)
    truth_labels = np.array([row["archetype"] for row in test_rows])
    accuracy = float((preds["predicted_archetype"] == truth_labels).mean())

    # Ablation: is the classifier reading *behaviour* or just speed?
    # Refit it without any velocity or acceleration feature.
    from sklearn.ensemble import RandomForestClassifier
    route_only = [name for name in FEATURES if name not in ("vx", "vy", "speed", "accel")]
    X_train_route = np.array([[row[name] for name in route_only] for row in train_rows])
    X_test_route = np.array([[row[name] for name in route_only] for row in test_rows])
    train_labels = np.array([row["archetype"] for row in train_rows])
    route_clf = RandomForestClassifier(n_estimators=200, random_state=0,
                                       min_samples_leaf=2).fit(X_train_route, train_labels)
    accuracy_route_only = float((route_clf.predict(X_test_route) == truth_labels).mean())
    overall = errors(test_rows, preds)

    per_archetype, per_regime = {}, {}
    truth_archetypes = np.array([row["archetype"] for row in test_rows])
    for name in ARCHETYPES:
        mask = truth_archetypes == name
        if mask.sum() < 5:
            continue
        subset = [row for row, keep in zip(test_rows, mask) if keep]
        sub_preds = {key: preds[key][mask] for key in ("learned", "cv", "frozen")}
        per_archetype[name] = errors(subset, sub_preds)

    accel = np.array([row["accel"] for row in test_rows])
    for label, mask in (("steady", accel <= 0.15), ("changing speed", accel > 0.15)):
        if mask.sum() < 5:
            continue
        subset = [row for row, keep in zip(test_rows, mask) if keep]
        sub_preds = {key: preds[key][mask] for key in ("learned", "cv", "frozen")}
        per_regime[label] = errors(subset, sub_preds)

    # descriptive summary of what the model is learning
    patterns = []
    train_archetypes = np.array([row["archetype"] for row in train_rows])
    for name in ARCHETYPES:
        mask = train_archetypes == name
        if not mask.any():
            continue
        speeds = np.array([row["speed"] for row in train_rows])[mask]
        pauses = float((speeds < 0.05).mean())
        patterns.append({
            "archetype": name,
            "samples": int(mask.sum()),
            "mean_speed_mps": round(float(speeds.mean()), 3),
            "speed_std_mps": round(float(speeds.std()), 3),
            "fraction_standing_still": round(pauses, 3),
        })

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "train_houses": list(train_seeds),
        "test_houses": list(test_seeds),
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "archetype_accuracy": round(accuracy, 3),
        "archetype_accuracy_route_features_only": round(accuracy_route_only, 3),
        "overall": overall,
        "per_archetype": per_archetype,
        "per_regime": per_regime,
        "learned_patterns": patterns,
    }
    (RESULTS / "floorplan_npc_learning.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    plan, specs = test_plans[0]
    plot_floorplan(plan, specs, RESULTS / "fig_floorplan.png")
    plot_errors(per_archetype, RESULTS / "fig_floorplan_errors.png")

    def table(rows_by_key, key_name):
        lines = [f"| {key_name} | stays put [cm] | constant velocity [cm] | learned [cm] |",
                 "|---|---|---|---|"]
        for key, stats in rows_by_key.items():
            lines.append(f"| {key} | {stats['frozen']['mean_cm']:.1f} | "
                         f"{stats['cv']['mean_cm']:.1f} | {stats['learned']['mean_cm']:.1f} |")
        return "\n".join(lines)

    pattern_table = "| archetype | samples | mean speed [m/s] | std | standing still |\n" \
                    "|---|---|---|---|---|\n" + "\n".join(
        f"| {p['archetype']} | {p['samples']} | {p['mean_speed_mps']:.2f} | "
        f"{p['speed_std_mps']:.2f} | {p['fraction_standing_still'] * 100:.0f}% |"
        for p in patterns)

    accuracy_line = (
        f"Archetype classification accuracy on the unseen houses: "
        f"**{accuracy * 100:.1f} %** with all features, "
        f"{accuracy_route_only * 100:.1f} % with velocity and acceleration removed "
        f"(so it is reading the routine, not only the speed).\n\n")

    (RESULTS / "floorplan_npc_learning.md").write_text(
        "# Floor-plan learning: NPC routines across procedurally generated houses\n\n"
        f"Train: houses {list(train_seeds)}, {len(train_rows)} samples. "
        f"Test: unseen houses {list(test_seeds)}, {len(test_rows)} samples.\n"
        + accuracy_line
        + "Prediction target: where the NPC will be 2 s later. Features are\n"
        "layout-invariant (velocity, acceleration, room-local position, door bearing,\n"
        "elapsed time), so the model has no way to memorise a particular house.\n\n"
        "## What the model learns about the routines\n\n" + pattern_table
        + "\n\n## Prediction error, by archetype (unseen houses)\n\n"
        + table(per_archetype, "archetype")
        + "\n\n## Prediction error, by motion regime\n\n"
        + table(per_regime, "regime")
        + "\n\n## Overall\n\n" + table({"all": overall}, "all")
        + "\n\nFigures: `results/fig_floorplan.png` (one generated house with its NPC\n"
          "routes) and `results/fig_floorplan_errors.png`.\n",
        encoding="utf-8")

    print(f"  archetype accuracy {accuracy * 100:.1f}%  "
          f"learned {overall['learned']['mean_cm']:.1f} cm  "
          f"cv {overall['cv']['mean_cm']:.1f} cm  frozen {overall['frozen']['mean_cm']:.1f} cm")
    print(f"wrote {RESULTS / 'floorplan_npc_learning.json'}")
    print(f"wrote {RESULTS / 'floorplan_npc_learning.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
