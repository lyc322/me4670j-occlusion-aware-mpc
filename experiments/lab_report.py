"""Check experiment completeness and plot the final lab results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.lab_evaluation import jobs


def collision(row):
    return row["status"] == "collision" or row["footprint_contact_s"] is not None


def time_score(row):
    return row["time"] if row["safe_success"] else 90.0


def wilson(k, n):
    p = k / n
    z2 = 1.96 ** 2
    radius = 1.96 * (p * (1 - p) / n + z2 / (4 * n**2)) ** 0.5
    return [(p + z2 / (2 * n) - radius) / (1 + z2 / n),
            (p + z2 / (2 * n) + radius) / (1 + z2 / n)]


def summary(rows):
    n = len(rows)
    docks = sum(r["safe_success"] for r in rows)
    crashes = sum(collision(r) for r in rows)
    gap = [r["footprint_dynamic_gap_m"] for r in rows if r["footprint_dynamic_gap_m"] is not None]
    return {
        "n": n, "safe_docks": docks, "collisions": crashes, "safe_rate_ci95": wilson(docks, n),
        "collision_rate_ci95": wilson(crashes, n),
        "timeouts_without_contact": sum(r["status"] == "timeout" and not collision(r) for r in rows),
        "restricted_mean_s": float(np.mean([time_score(r) for r in rows])),
        "successful_mean_s": float(np.mean([r["time"] for r in rows if r["safe_success"]])) if docks else None,
        "dynamic_gap_p10_m": float(np.percentile(gap, 10)) if gap else None,
        "retreats": sum("retreat" in r["mode_steps"] for r in rows),
        "reroutes": sum("reroute" in r["mode_steps"] for r in rows),
        "median_run_cycle_p95_ms": float(np.median([r["cycle_p95_ms"] for r in rows])),
        "mean_run_deadline_miss_rate": float(np.mean([r["cycle_miss_rate"] for r in rows])),
    }


def paired(groups):
    rng = np.random.default_rng(721)
    result = []
    for (layout, traffic, method), group in sorted(groups.items()):
        if method == "adaptive":
            continue
        reference = {row["seed"]: row for row in groups[layout, traffic, "adaptive"]}
        pairs = [(reference[row["seed"]], row) for row in group]
        indices = rng.integers(0, len(pairs), size=(5000, len(pairs)))
        deltas = {}
        for name, key in (("success_probability", lambda r: int(r["safe_success"])),
                          ("collision_probability", lambda r: int(collision(r))),
                          ("restricted_seconds", time_score)):
            values = np.array([key(a) - key(b) for a, b in pairs])
            deltas[name] = {"estimate": float(values.mean()),
                            "ci95": np.percentile(values[indices].mean(axis=1), [2.5, 97.5]).tolist()}
        result.append({"layout": layout, "traffic": traffic, "baseline": method, "delta_adaptive_minus_baseline": deltas})
    return result


def probe_plot(probe, groups, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for i, layout in enumerate(("base", "offset")):
        for j, method in enumerate(("fixed_probe", "adaptive")):
            rows = [r for r in probe if r["layout"] == layout and r["method"] == method]
            early = sum(r["lead_to_conflict_zone_s"] is not None
                        and r["lead_to_conflict_zone_s"] > 0 for r in rows)
            axes[0].bar(i * 3 + j, early, color=("#8c9baa", "#166c66")[j], width=.68)
            axes[0].text(i * 3 + j, early + .45, f"{early}/{len(rows)}", ha="center")
            s = summary(groups[layout, "oncoming", method])
            height = s["safe_docks"]
            axes[1].bar(i * 3 + j, height, color=("#8c9baa", "#166c66")[j], width=.68)
            axes[1].text(i * 3 + j, height + .45, f"{height}/{s['n']}", ha="center")
    for ax, title in zip(axes, ("Tracks confirmed before entering conflict zone", "Safe docking in oncoming encounters")):
        ax.set_title(title, fontsize=11)
        ax.set(xticks=[0, 1, 3, 4], xticklabels=["Base\nFixed", "Base\nSelected", "Offset\nFixed", "Offset\nSelected"],
               ylim=(0, 23), ylabel="Trials out of 20")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "lab-probe-ablation.png", dpi=170)
    plt.close(fig)


def compare_plot(summaries, output):
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.4), layout="constrained")
    for i, layout in enumerate(("base", "offset")):
        for j, traffic in enumerate(("clear", "crossing", "oncoming", "blocked")):
            ax = axes[i, j]
            rows = [r for r in summaries if r["layout"] == layout and r["traffic"] == traffic]
            rows.sort(key=lambda r: r["method"] == "adaptive")
            y = np.arange(len(rows))
            hue = ["#166c66" if row["method"] == "adaptive" else "#8595a6" for row in rows]
            ax.barh(y, [r["restricted_mean_s"] for r in rows], color=hue, height=.62)
            for k, row in enumerate(rows):
                ax.text(row["restricted_mean_s"] - 1.5, k, f"{row['safe_docks']}/{row['n']} docked",
                        ha="right", va="center", color="white", fontsize=9)
            ax.set(yticks=y, yticklabels=[r["method"] for r in rows], xlim=(0, 94),
                   xlabel="Restricted time (s)", title=f"{layout.capitalize()} · {traffic}")
            ax.axvline(90, color="#9f5454", linewidth=1, linestyle=":")
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "lab-closed-loop.png", dpi=170)
    plt.close(fig)


def sweep_plot(sweep, output):
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.4), layout="constrained")
    durations = sorted({s["blockage_seconds"] for s in sweep})
    ys = [10.25, 11.25, 12.25]
    baseline = {s["bypass_y"]: s["bypass_length_m"] for s in sweep}
    for ax, method in zip(axes, ("adaptive", "fixed", "short", "bypass")):
        cells = {(s["blockage_seconds"], s["bypass_y"]): s for s in sweep if s["method"] == method}
        matrix = [[cells[d, y]["restricted_mean_s"] for d in durations] for y in ys]
        img = ax.imshow(matrix, cmap="YlGnBu", vmin=40, vmax=90, aspect="auto")
        for i, y in enumerate(ys):
            for j, d in enumerate(durations):
                v = cells[d, y]
                color = "white" if matrix[i][j] >= 74 else "#213244"
                ax.text(j, i, f"{matrix[i][j]:.1f} s\nR {v['reroutes']}/{v['n']}",
                        ha="center", va="center", color=color, fontsize=8.5)
        ax.set(xticks=range(len(durations)), xticklabels=[int(d) for d in durations], xlabel="Blockage dwell (s)",
               yticks=range(3), yticklabels=[f"{baseline[y]:.1f}" for y in ys], title=method.capitalize())
    axes[0].set_ylabel("Bypass reference length (m)")
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    fig.suptitle("Blockage and bypass cost · R shows reroutes per trial", fontsize=11)
    fig.colorbar(img, ax=axes, label="Mean restricted time (s)", shrink=.80)
    fig.savefig(output / "lab-route-sweep.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, nargs="+", required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [json.loads(line) for path in args.raw for line in path.read_text(encoding="utf-8").splitlines()]
    seen = set(tuple(row["job"]) for row in runs)
    expected = set(jobs())
    if seen != expected or len(runs) != len(seen):
        raise ValueError(f"Missing {len(expected - seen)}, unexpected {len(seen - expected)}, duplicates {len(runs) - len(seen)}")
    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    if len({(r["layout"], r["method"], r["seed"]) for r in probe}) != 80 or len(probe) != 80:
        raise ValueError("Probe matrix is incomplete or contains duplicates")
    main_groups, sweep_groups = defaultdict(list), defaultdict(list)
    for r in runs:
        if r["group"] in ("main", "crossing"):
            main_groups[r["layout"], r["traffic"], r["method"]].append(r)
        else:
            sweep_groups[r["blockage_seconds"], r["bypass_y"], r["method"]].append(r)
    main_summary = [{"layout": l, "traffic": t, "method": m, **summary(group)}
                    for (l,t,m), group in sorted(main_groups.items())]
    sweep_summary = [{"blockage_seconds": d, "bypass_y": y, "method": m,
                      "bypass_length_m": group[0]["reference_bypass_m"], **summary(group)}
                     for (d,y,m), group in sorted(sweep_groups.items())]
    by_probe = []
    for layout, method in sorted({(r["layout"], r["method"]) for r in probe}):
        rows = [r for r in probe if (r["layout"], r["method"]) == (layout, method)]
        lead = [r["lead_to_conflict_zone_s"] for r in rows if r["lead_to_conflict_zone_s"] is not None]
        by_probe.append({"layout": layout, "method": method, "n": len(rows),
                         "early": sum(v > 0 for v in lead),
                         "median_lead_s": float(np.median(lead)) if lead else None,
                         "view_x_m": rows[0]["view_x_m"], "retreat_length_m": rows[0]["retreat_length_m"],
                         "retreat_wall_clearance_m": rows[0]["retreat_wall_clearance_m"]})
    report = {"closed_loop_runs": len(runs), "probe_runs": len(probe), "primary": main_summary,
              "paired_ci_per_layout": paired(main_groups), "sweep": sweep_summary, "probe": by_probe,
              "timing_note": "Per-run deadlines measured with concurrent simulation; host contention may increase latency.",
              "contact_note": "Moving discs interpolated between ticks and static clearance sampled at five positions per interval."}
    (args.out / "lab-final-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (args.out / "lab-final-runs.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in sorted(runs, key=lambda row: repr(row["job"]))),
        encoding="utf-8",
    )
    probe_plot(probe, main_groups, args.out)
    compare_plot(main_summary, args.out)
    sweep_plot(sweep_summary, args.out)


if __name__ == "__main__":
    main()
