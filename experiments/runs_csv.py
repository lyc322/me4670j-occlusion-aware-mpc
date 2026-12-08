"""Write a compact per-run CSV (scalars only) from a benchmark JSON.

    python -m experiments.runs_csv results/benchmark_random.json

Keeps the repository self-contained without committing the per-step logs: one row per
run with every metric the report quotes.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys

FIELDS = ["scenario", "method", "instance", "phase", "speed_scale", "status", "success",
          "time", "t_steps", "path_length", "final_pos_err", "final_head_err_deg",
          "min_clear_target", "min_clear_static", "collision_speed", "collision_rel_speed",
          "risk_overlap_mean", "risk_overlap_max", "near_miss_ratio",
          "solve_ms_mean", "solve_ms_p95", "solve_ms_max", "mpc_failures",
          "loop_ms_mean", "loop_ms_p95", "loop_ms_p99", "deadline_miss_ratio",
          "slack_dyn_max", "slack_dyn_steps", "config_hash"]


def main(argv=None) -> int:
    src = pathlib.Path(argv[0] if argv else "results/benchmark_random.json")
    rows = json.load(open(src, encoding="utf-8"))
    dst = src.with_name(src.stem + "_runs.csv")
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key) for key in FIELDS}
            for key in ("success",):
                record[key] = int(bool(row.get(key)))
            writer.writerow(record)
    print(f"{dst}: {len(rows)} runs, {dst.stat().st_size / 1e3:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
