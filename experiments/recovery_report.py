"""Summarize and plot the complete held-out junction matrix."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.lab_report import collision, summary, time_score
from experiments.lab_benchmark import experiment
from experiments.recovery_matrix import METHODS, REGIMES, cases
from simulation.dynamic_obstacle import TargetSet


def paired(by_group):
    result = []
    rng = np.random.default_rng(472)
    for layout, regime in sorted(by_group):
        data = by_group[layout, regime]
        for old, new in (("rule", "snapshot"), ("snapshot", "history")):
            pairs = [(series[old], series[new]) for series in data.values()]
            losses = np.asarray([
                [int(new_row["safe_success"]) - int(old_row["safe_success"]),
                 int(collision(new_row)) - int(collision(old_row)),
                 time_score(new_row) - time_score(old_row)] for old_row, new_row in pairs
            ])
            indices = rng.integers(len(pairs), size=(5000, len(pairs)))
            ci = np.percentile(losses[indices].mean(axis=1), [2.5, 97.5], axis=0)
            result.append({
                "layout": layout, "regime": regime, "baseline": old, "comparison": new,
                "gains": sum(b["safe_success"] and not a["safe_success"] for a, b in pairs),
                "regressions": sum(a["safe_success"] and not b["safe_success"] for a, b in pairs),
                "safe_dock_delta": float(losses[:, 0].mean()), "safe_dock_delta_ci95": ci[:, 0].tolist(),
                "contact_delta": float(losses[:, 1].mean()), "contact_delta_ci95": ci[:, 1].tolist(),
                "restricted_time_delta_s": float(losses[:, 2].mean()),
                "restricted_time_delta_ci95_s": ci[:, 2].tolist(),
            })
    return result


def plots(tables, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.3), layout="constrained")
    labels = ("Rule trigger", "Snapshot", "History")
    colors = ("#7c8b9b", "#2563a0", "#148173")
    for i, layout in enumerate(("base", "baffle")):
        for j, regime in enumerate(REGIMES):
            ax = axes[i, j]
            rows = [tables[layout, regime, m] for m in METHODS]
            ax.barh(labels, [r["restricted_mean_s"] for r in rows], color=colors)
            for k, row in enumerate(rows):
                ax.text(row["restricted_mean_s"] - 2, k, f"{row['safe_docks']}/{row['n']} docked",
                        color="white", ha="right", va="center", fontsize=9)
            ax.set(title=f"{layout.capitalize()} · {regime}", xlim=(0, 94),
                   xlabel="Restricted docking time (s)")
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.22)
            ax.set_axisbelow(True)
    fig.suptitle("Recoverability and observation history · paired held-out trials")
    fig.savefig(out / "recovery-formal-comparison.png", dpi=170)
    plt.close(fig)


def margin_plot(rows, out):
    arrivals = {}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6), sharex=True, sharey=True, layout="constrained")
    for row in rows:
        if row["detected_at_s"] is None or row["traffic"] == "clear":
            continue
        key = tuple(row["key"][:3])
        if key not in arrivals:
            scenario, *_ = experiment(row["layout"], row["traffic"], row["seed"],
                                      pedestrian_speed=row["pedestrian_speed"],
                                      pedestrian_delay=row["pedestrian_delay"])
            target = TargetSet.from_specs(scenario.targets, .25).targets[0]
            arrivals[key] = next(
                (float(t) for t in np.arange(target.delay, 90, .05)
                 if target.state_at(t)["pos"][0] <= row["probe_x"]), None)
        if arrivals[key] is not None:
            row["probe_line_observation_lead_s"] = arrivals[key] - row["detected_at_s"]
    for ax, method, title in zip(axes, METHODS, ("Rule trigger", "Snapshot", "History")):
        group = [r for r in rows if r["strategy"] == method and "probe_line_observation_lead_s" in r]
        for marker, label, color, subset in (
            ("o", "Docked", "#138273", [r for r in group if r["safe_success"]]),
            ("x", "Contact", "#b24739", [r for r in group if collision(r)]),
            ("s", "Other failure", "#ac792a", [r for r in group if not r["safe_success"] and not collision(r)]),
        ):
            ax.scatter([r["probe_line_observation_lead_s"] for r in subset],
                       [r["bay_distance_at_detection_m"] for r in subset],
                       s=22, c=color, marker=marker, label=label, alpha=.7)
        ax.axvline(0, color="#8795a5", linestyle=":", linewidth=1)
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Robot-to-refuge distance at detection (m)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, frameon=False)
    fig.supxlabel("Pedestrian reaching probe line minus first track confirmation (s)")
    fig.suptitle("Observed warning time and refuge distance")
    fig.savefig(out / "recovery-warning-margin.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    expected = {key for key, _ in cases(range(300, 320), ("base", "baffle"))}
    rows = [json.loads(line) for path in args.raw for line in path.read_text(encoding="utf-8").splitlines()]
    seen = {tuple(row["key"]) for row in rows}
    if expected != seen or len(seen) != len(rows):
        raise ValueError(f"Expected 480 unique runs; missing {len(expected-seen)}, duplicate {len(rows)-len(seen)}")
    by_method, by_group = defaultdict(list), defaultdict(lambda: defaultdict(dict))
    for row in rows:
        layout, regime, seed, method = row["key"]
        row["safe_success"] = row["safe_dock"]
        row["footprint_dynamic_gap_m"] = row["footprint_pedestrian_gap_m"]
        by_method[layout, regime, method].append(row)
        by_group[layout, regime][seed][method] = row
    tables = {}
    for key, group in by_method.items():
        passed = [row["junction_time_s"] for row in group
                  if row["safe_success"] and row["junction_time_s"] is not None]
        tables[key] = {**summary(group),
                       "successful_junction_median_s": float(np.median(passed)) if passed else None,
                       "runs_with_unverified_action": sum(
                           any(mode.startswith("unverified") for mode in row["recovery_steps"]) for row in group)}
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"closed_loop_runs": len(rows), "holdout_seeds": list(range(300, 320)),
              "deadline_s": 90, "timing_under_parallel_load": True,
              "methods": [{"layout": l, "regime": r, "strategy": m, **item}
                          for (l, r, m), item in sorted(tables.items())],
              "paired_differences": paired(by_group)}
    (args.out / "recovery-formal-summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    margin_plot(rows, args.out)
    with (args.out / "recovery-formal-runs.jsonl").open("w", encoding="utf-8") as file:
        for row in sorted(rows, key=lambda row: row["key"]):
            print(json.dumps(row, allow_nan=False), file=file)
    plots(tables, args.out)


if __name__ == "__main__":
    main()
