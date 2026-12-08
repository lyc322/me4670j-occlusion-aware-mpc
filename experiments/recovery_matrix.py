"""Resumable, held-out paired trial matrix for junction recoverability."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.recovery_benchmark import evaluate


METHODS = {"rule": (False, False), "snapshot": (True, False), "history": (True, True)}
REGIMES = {"clear": None, "early": (9.0, 12.0), "critical": (13.0, 16.0), "late": (17.0, 20.0)}


def cases(seeds, layouts):
    for layout, (regime, timing), seed in product(layouts, REGIMES.items(), seeds):
        rng = np.random.default_rng(seed + 10000)
        speed = float(rng.uniform(0.65, 1.2)) if timing else None
        delay = float(rng.uniform(*timing)) if timing else None
        bay = float(rng.choice([-0.45, 0.0, 0.30]))
        for method, variant in METHODS.items():
            yield (layout, regime, seed, method), (
                layout, "oncoming" if timing else "clear", seed, speed, delay, bay, *variant)


def worker(key, payload):
    row, log = evaluate(payload)
    row.update(key=key, regime=key[1], strategy=key[3])
    row["log_excerpt"] = [
        {field: step[field] for field in
         ("t", "x", "y", "applied_v", "mode", "recovery_action", "clear_target", "clear_static")}
        for step in log[::5]
    ] if key[2] == 300 else []
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--start", type=int, default=300)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--layouts", nargs="+", choices=("base", "baffle"), default=("base", "baffle"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    complete = {tuple(json.loads(line)["key"])
                for line in args.out.read_text(encoding="utf-8").splitlines()} if args.out.exists() else set()
    jobs = [(key, payload) for key, payload in cases(range(args.start, args.start + args.count), args.layouts)
            if key not in complete]
    print(f"{len(complete)} complete, {len(jobs)} remaining", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("a", encoding="utf-8") as file:
        futures = [pool.submit(worker, key, payload) for key, payload in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            print(json.dumps(future.result(), allow_nan=False), file=file, flush=True)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
