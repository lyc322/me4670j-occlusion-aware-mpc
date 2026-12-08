"""Ablation of the D1 components on the blind-corner failure.

D1 = C + three switchable changes (see ``configs/methods.yaml``).  This script turns
them on one at a time so the report can say *which* part fixes which failure instead of
only comparing the final method:

    python -m experiments.ablation_d1 [--scenarios blind_wall1_fast corner_fast]
                                      [--instances 6]

Outputs ``results/ablation_d1.json`` and ``.md``.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from experiments import scenarios
from experiments.metrics import summarise
from simulation.simulator import ClosedLoopSimulator

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"

VARIANTS = [
    ("C", dict(min_vcap=0.05, directional_block=False, escape_commit=False,
               yield_offset=False), "C baseline"),
    ("+stop", dict(min_vcap=0.0, directional_block=False, escape_commit=False,
                   yield_offset=False), "a true stop"),
    ("+dir", dict(min_vcap=0.0, directional_block=True, escape_commit=False,
                  yield_offset=False), "+ directional block"),
    ("+esc", dict(min_vcap=0.0, directional_block=True, escape_commit=True,
                  yield_offset=False), "+ escape commit"),
    ("+yield", dict(min_vcap=0.0, directional_block=True, escape_commit=False,
                    yield_offset=True), "+ lateral yield (off in D)"),
]


def run_variant(scenario, flags):
    sim = ClosedLoopSimulator(scenario, method="C", seed=0)
    sim.profile.update(flags)
    sim.risk.min_vcap = float(flags["min_vcap"])
    return sim.run()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="D1 ablation")
    parser.add_argument("--scenarios", nargs="+",
                        default=["blind_wall1_fast", "corner_fast"])
    parser.add_argument("--instances", type=int, default=6)
    args = parser.parse_args(argv)

    rows = []
    for name in args.scenarios:
        base = scenarios.get(name)
        for index in range(args.instances):
            case = base.with_instance(index)
            for label, flags, _ in VARIANTS:
                result = run_variant(case, flags)
                result["variant"] = label
                result["scenario"] = name
                result["instance"] = index
                rows.append({k: v for k, v in result.items() if k not in {"frames"}})
                print(f"{name:18s} i={index} {label:7s} {result['status']:10s} "
                      f"t={result['time']:6.1f} clr={result['min_clear_target']:6.2f} "
                      f"fails={result['mpc_failures']}", flush=True)

    summary = {}
    for label, _, _ in VARIANTS:
        for name in args.scenarios:
            sub = [r for r in rows if r["variant"] == label and r["scenario"] == name]
            if sub:
                summary.setdefault(label, {})[name] = summarise(sub)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ablation_d1.json").write_text(
        json.dumps({"variants": summary, "runs": rows}, indent=1, ensure_ascii=False),
        encoding="utf-8")

    lines = ["# D1 component ablation", "",
             "Each row turns one more component on top of C, on the same instances.",
             ""]
    for name in args.scenarios:
        lines += [f"## {name}", "",
                  "| variant | what is added | docked | collisions | mean time [s] | "
                  "median clearance [m] |",
                  "|---|---|---|---|---|---|"]
        for label, _, text in VARIANTS:
            stats = summary.get(label, {}).get(name)
            if not stats:
                continue
            docked = int(round(stats["success_rate"] * stats["runs"]))
            lines.append(f"| {label} | {text} | {docked}/{stats['runs']} | "
                         f"{int(round(stats['collision_rate'] * stats['runs']))} | "
                         f"{stats['mean_time']:.1f} | "
                         f"{stats['min_clear_target_median']:.2f} |")
        lines.append("")
    (RESULTS / "ablation_d1.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {RESULTS / 'ablation_d1.md'} and .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
