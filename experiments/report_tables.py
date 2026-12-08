"""Print the markdown tables of the V3 report sections from the result JSON files.

    python -m experiments.report_tables

Reads ``results/benchmark_random.json`` (A/B/C, 20 instances),
``results/benchmark_random_D.json`` (C/D, 10 instances) and
``results/benchmark_unseen.json`` (A/B/C/D on the unseen maps) when present, and prints
the tables for ``REPORT_zh.md`` §8.6 / §8.10 / §8.11.
"""
from __future__ import annotations

import json
import pathlib

from experiments.metrics import paired_compare, summarise, wilson_interval

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"


def load(name):
    path = RESULTS / name
    if not path.exists():
        return []
    return json.load(open(path, encoding="utf-8"))


def table(rows, methods):
    print("| 场景 | " + " | ".join(methods) + " |")
    print("|---|" + "---|" * len(methods))
    scenarios_seen = []
    for row in rows:
        if row["scenario"] not in scenarios_seen:
            scenarios_seen.append(row["scenario"])
    for scenario in scenarios_seen:
        cells = []
        for method in methods:
            sub = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            if not sub:
                cells.append("-")
                continue
            k = sum(r["success"] for r in sub)
            stats = summarise(sub)
            cells.append(f"{k}/{len(sub)} ({stats['min_clear_target_median']:.2f} m)")
        print(f"| {scenario} | " + " | ".join(cells) + " |")


def aggregate(rows, methods):
    print("| 方法 | 成功率 | 碰撞 | 平均时间 | 间隙中位数 | p5 |")
    print("|---|---|---|---|---|---|")
    for method in methods:
        sub = [r for r in rows if r["method"] == method and "static" not in r["scenario"]]
        if not sub:
            continue
        k = sum(r["success"] for r in sub)
        lo, hi = wilson_interval(k, len(sub))
        stats = summarise(sub)
        print(f"| {method} | {k}/{len(sub)} = {k / len(sub) * 100:.1f} % "
              f"[{lo * 100:.1f}, {hi * 100:.1f}] | "
              f"{sum(r['status'] == 'collision' for r in sub)} | "
              f"{stats['mean_time']:.1f} s | {stats['min_clear_target_median']:.2f} m | "
              f"{stats['min_clear_target_p5']:.2f} m |")


def main() -> int:
    main_rows = load("benchmark_random.json")
    d_rows = load("benchmark_random_D.json")
    unseen_rows = load("benchmark_unseen.json")

    if main_rows:
        print("## 8.6 tables (A/B/C, 20 instances)")
        print(f"runs: {len(main_rows)}, "
              f"instances: {len({(r['scenario'], r['instance']) for r in main_rows})}")
        table(main_rows, ["A", "B", "C"])
        print()
        aggregate(main_rows, ["A", "B", "C"])

    if main_rows and d_rows:
        merged = [r for r in main_rows if r["method"] in ("B", "C")] + d_rows
        print("\n## 8.10 tables (C vs D, shared instances)")
        print(f"D runs: {len(d_rows)}")
        table(merged, ["B", "C", "D"])
        print()
        aggregate(merged, ["B", "C", "D"])
        dynamic = [r for r in merged if "static" not in r["scenario"]]
        for a, b in (("B", "C"), ("C", "D")):
            res = paired_compare(dynamic, a, b)
            print(f"\n{a} vs {b}: pairs={res['pairs']}  a-win={res['a_win_b_fail']}  "
                  f"b-win={res['b_win_a_fail']}  p={res['p_value']:.3f}  "
                  f"dt={res['time_diff_mean_s']:+.1f}s  "
                  f"dc={res['clearance_diff_mean_m']:+.2f} m")

    if unseen_rows:
        print("\n## 8.11 tables (unseen maps)")
        print(f"runs: {len(unseen_rows)}")
        table(unseen_rows, ["A", "B", "C", "D"])
        print()
        aggregate(unseen_rows, ["A", "B", "C", "D"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
