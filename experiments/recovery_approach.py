"""Run the corridor rule baseline with a fixed speed cap before the blind junction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments.recovery_benchmark import evaluate
from experiments.recovery_matrix import REGIMES, cases


def worker(job):
    (layout, regime, seed, _), payload = job
    result, _ = evaluate(payload, slow_approach=True)
    fields = ("safe_dock", "status", "time", "detected_at_s", "footprint_pedestrian_gap_m",
              "mode_transitions")
    return {"layout": layout, "regime": regime, "seed": seed, "variant": "slow_approach",
            **{field: result[field] for field in fields}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=int, default=300)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=("critical",))
    args = parser.parse_args()

    matrix = cases(range(args.start, args.start + args.count), ("base", "baffle"))
    jobs = [(key, payload) for key, payload in matrix if key[1] in args.regimes and key[3] == "rule"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf-8") as output:
        for row in pool.map(worker, jobs):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    main()
