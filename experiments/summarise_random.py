"""Summarise randomised benchmark files: Wilson intervals, paired tests, collision detail.

    python -m experiments.summarise_random results/benchmark_random.json \
                                         results/benchmark_random_D.json

Several files are merged, so the A/B/C run and the D run (same instances) can be
compared pairwise.  Prints the tables quoted in ``REPORT_zh.md`` §8.6 / §8.10.
"""
from __future__ import annotations

import json
import sys

from experiments.metrics import paired_compare, summarise, wilson_interval


def main(argv=None) -> int:
    paths = argv or ["results/benchmark_random.json"]
    rows: list[dict] = []
    for path in paths:
        rows.extend(json.load(open(path, encoding="utf-8")))
    methods = sorted({r["method"] for r in rows})
    print(f"{len(rows)} runs from {len(paths)} file(s); methods {methods}; "
          f"{len({(r['scenario'], r['instance']) for r in rows})} instances")

    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["method"]), []).append(row)

    header = f"\n{'scenario':18s} {'m':2s} {'n':>2s} {'succ':>4s} {'95% CI':>13s} " \
             f"{'coll':>4s} {'time':>6s} {'clr_med':>7s} {'clr_p5':>6s} {'near':>5s} " \
             f"{'loop95':>6s}"
    print(header)
    for (scenario, method), runs in sorted(groups.items()):
        stats = summarise(runs)
        success = sum(r["success"] for r in runs)
        lo, hi = wilson_interval(success, len(runs))
        print(f"{scenario:18s} {method:2s} {len(runs):2d} {success:4d} "
              f"{lo:5.2f}-{hi:5.2f} "
              f"{sum(r['status'] == 'collision' for r in runs):4d} "
              f"{stats['mean_time']:6.1f} {stats['min_clear_target_median']:7.2f} "
              f"{stats['min_clear_target_p5']:6.2f} {stats['mean_near_miss_ratio']:5.2f} "
              f"{stats['p95_loop_ms']:6.1f}")

    dynamic = [r for r in rows if "static" not in r["scenario"]]
    print("\n=== dynamic aggregate")
    for method in methods:
        sub = [r for r in dynamic if r["method"] == method]
        if not sub:
            continue
        stats = summarise(sub)
        success = sum(r["success"] for r in sub)
        lo, hi = wilson_interval(success, len(sub))
        print(f"{method}: {success}/{len(sub)} = {success / len(sub):.3f} "
              f"[{lo:.3f}, {hi:.3f}]  collisions "
              f"{sum(r['status'] == 'collision' for r in sub)}  "
              f"time {stats['mean_time']:.1f}s  "
              f"clr_med {stats['min_clear_target_median']:.2f} "
              f"clr_p5 {stats['min_clear_target_p5']:.2f}  "
              f"near {stats['mean_near_miss_ratio']:.2f}  "
              f"loop p95 {stats['p95_loop_ms']:.0f} ms")

    print("\n=== paired comparisons (same instance)")
    pairs = [("A", "B"), ("B", "C"), ("A", "C"), ("C", "D"), ("B", "D")]
    for a, b in pairs:
        if a not in methods or b not in methods:
            continue
        res = paired_compare(dynamic, a, b)
        print(f"{a} vs {b}: pairs={res['pairs']}  "
              f"{a} win/{b} fail={res['a_win_b_fail']}  "
              f"{b} win/{a} fail={res['b_win_a_fail']}  p={res['p_value']:.3f}  "
              f"time diff {res['time_diff_mean_s']:+.1f}s  "
              f"clearance diff {res['clearance_diff_mean_m']:+.2f} m")

    print("\n=== collisions detail")
    for row in rows:
        if row["status"] == "collision":
            print(f"{row['scenario']:18s} i={row['instance']} {row['method']} "
                  f"phase={row['phase']:.1f} x{row['speed_scale']:.2f} "
                  f"robot_speed={row['collision_speed']:.2f} "
                  f"rel={row.get('collision_rel_speed')} "
                  f"clr={row['min_clear_target']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
