"""Benchmark: methods x scenarios x encounter phases (guide section 06 / Phase 6).

Usage (from the ``code`` directory, with the project venv):

    python -m experiments.benchmark                     # full matrix
    python -m experiments.benchmark --phases 0 3        # fewer encounter phases
    python -m experiments.benchmark --scenarios corner crossing --methods A B C

The output is ``results/benchmark.json`` (all runs) and ``results/benchmark.csv``
(aggregated per scenario/method), which ``experiments/plot_results.py`` turns into the
figures of the report.

Each run is fully deterministic given (scenario, phase, method, seed). The ``phase``
shifts every dynamic target's schedule, so the same scene is sampled with different
encounters - which is necessary because the robot cannot know when a hidden target
decides to appear. All methods see the identical schedule for a given phase.
"""
from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from experiments import scenarios
from experiments.metrics import group, markdown_table, save
from simulation.simulator import ClosedLoopSimulator

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")


def run_one(scenario, method: str, phase: float, seed: int) -> dict:
    sim = ClosedLoopSimulator(scenario.with_phase(phase), method=method, seed=seed)
    result = sim.run()
    result["phase"] = float(phase)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ME4670J phase-6 benchmark")
    parser.add_argument("--methods", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--phases", nargs="+", type=float, default=[0.0, 2.0, 4.0, 6.0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=os.path.join(RESULTS_DIR, "benchmark.json"))
    args = parser.parse_args(argv)

    scenario_list = (scenarios.build_all() if args.scenarios is None
                     else [scenarios.get(name) for name in args.scenarios])
    rows: list[dict] = []
    t_start = time.perf_counter()
    for scenario in scenario_list:
        phases = args.phases if scenario.targets else [0.0]
        for phase in phases:
            for method in args.methods:
                t0 = time.perf_counter()
                result = run_one(scenario, method, phase, args.seed)
                result.pop("frames", None)
                rows.append(result)
                print(f"{scenario.name:20s} phase={phase:4.1f} {method}  "
                      f"{result['status']:10s} t={result['time']:6.1f}s "
                      f"clrT={result['min_clear_target']:6.2f} "
                      f"clrS={result['min_clear_static']:5.2f} "
                      f"risk={result['risk_overlap_mean']:.2f} "
                      f"pos={result['final_pos_err']*100:5.1f}cm "
                      f"ms={result['solve_ms_mean']:5.1f} "
                      f"[{time.perf_counter()-t0:5.1f}s wall]", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save(rows, args.out)
    summary = group(rows)
    print()
    print(markdown_table(summary, ["runs", "success_rate", "collision_rate",
                                   "mean_time", "mean_path_length",
                                   "min_clear_target_mean", "mean_risk_overlap",
                                   "mean_solve_ms", "p95_solve_ms"]))
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        keys = sorted({k for stats in summary.values() for k in stats})
        writer.writerow(["scenario", "method"] + keys)
        for (scenario, method), stats in sorted(summary.items()):
            writer.writerow([scenario, method] + [stats.get(k) for k in keys])
    print(f"\nsaved {args.out} and {csv_path} ({len(rows)} runs, "
          f"{time.perf_counter()-t_start:.0f}s wall)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
