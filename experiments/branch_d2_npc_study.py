"""Compare causal learned and Kalman predictions in the same branch controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from experiments.branch_d2_study import trial
from experiments.floorplan_npc_learning import TRAIN_SEEDS, collect, fit_models


def worker(payload):
    seed, models = payload
    row, _, _ = trial(("generated", 0, seed, "branch"), npc_models=models)
    row["key"] = ("generated", 0, seed, "branch_npc")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    samples, _ = collect(TRAIN_SEEDS)
    trained = fit_models(samples)
    models = {key: trained[key] for key in ("reg_x", "reg_y")}
    print(f"Fitted on {len(samples)} samples across training houses {TRAIN_SEEDS}", flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool, args.out.open("w", encoding="utf-8") as f:
        for row in pool.map(worker, [(seed,models) for seed in (951,952,953,954)]):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == "__main__":
    main()
