"""Run matched rule-only and recovery-filtered closed-loop trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
from pathlib import Path

from experiments.lab_benchmark import experiment, run
from experiments.lab_evaluation import footprint_check


def evaluate(case, *, slow_approach=False):
    layout, traffic, seed, speed, delay, bay, enabled, *extra = case
    history = bool(extra and extra[0])
    parameters = {"pedestrian_speed": speed, "pedestrian_delay": delay}
    result, log = run(layout, traffic, "adaptive", seed, recoverability=enabled,
                      bay_offset=bay, recovery_history=history, slow_approach=slow_approach,
                      **parameters)
    scenario, *_ = experiment(layout, traffic, seed, **parameters)
    contact, wall, pedestrian = footprint_check(log, scenario)
    restrictions = {"limit", "brake", "retreat", "unverified_brake", "unverified_egress"}
    result.update(
        footprint_contact_s=contact,
        footprint_wall_gap_m=wall,
        footprint_pedestrian_gap_m=pedestrian,
        safe_dock=result["success"] and contact is None,
        recovery_history=history,
        first_intervention_s=next((step["t"] for step in log
                                   if step["recovery_action"] in restrictions), None),
        mode_transitions=[
            [round(step["t"], 2), step["mode"]] for i, step in enumerate(log)
            if i == 0 or step["mode"] != log[i - 1]["mode"]
        ],
    )
    return result, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=150)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    args = parser.parse_args()
    pairs = [("base", "clear", None, None, 0.0)]
    if args.preset == "smoke":
        pairs += [("base", "oncoming", 0.95, 14.0, 0.0),
                  ("base", "oncoming", 0.65, 18.0, 0.0)]
    else:
        pairs += [("base", "oncoming", speed, delay, 0.0)
                  for speed, delay in product((0.65, 0.95, 1.20), (10.0, 14.0, 18.0))]
        pairs += [("base", "oncoming", 0.95, delay, -0.6) for delay in (14.0, 18.0)]
        pairs += [("offset", "oncoming", 0.95, delay, 0.0) for delay in (14.0, 18.0)]
    jobs = [(layout, traffic, args.seed, speed, delay, bay, enabled)
            for (layout, traffic, speed, delay, bay), enabled in product(pairs, (False, True))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.out.open("w", encoding="utf-8") as stream:
        futures = {pool.submit(evaluate, case): i for i, case in enumerate(jobs)}
        for future in as_completed(futures):
            row, log = future.result()
            if args.trace_dir:
                trace_path = args.trace_dir / f"case-{futures[future]:02}.jsonl"
                with trace_path.open("w", encoding="utf-8") as trace:
                    for step in log:
                        step = {key: value for key, value in step.items()
                                if key not in ("slack_dyn", "slack_risk")}
                        print(json.dumps(step, allow_nan=False), file=trace)
            record = json.dumps(row, allow_nan=False)
            print(record, file=stream, flush=True)
            print(record, flush=True)


if __name__ == "__main__":
    main()
