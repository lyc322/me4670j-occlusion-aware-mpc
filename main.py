"""ME4670J final project - occlusion-aware MPC docking (single entry point).

Examples (run from this directory with the project venv):

    python main.py --list
    python main.py --scenario corner --method C
    python main.py --scenario corner --method C --gif results/corner_C.gif
    python main.py --matrix                      # A/B/C on every scenario
    python main.py --phase1                       # Phase-1 acceptance check
    python main.py --all-defaults                 # default map, all three methods

The three controllers are selected with ``--method A|B|C``:

* ``A`` reactive MPC  - obstacles frozen at the current observation, no memory;
* ``B`` predictive MPC - Kalman-filter velocity prediction with 0.6 s coasting;
* ``C`` occlusion-aware MPC - B plus the blind-corner speed envelope and clearance
  potential (the contribution of this project).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

from experiments import scenarios
from experiments.metrics import group, markdown_table
from simulation.simulator import ClosedLoopSimulator


def print_result(result: dict) -> None:
    print(f"scenario      : {result['scenario']}  (phase {result.get('phase', 0.0):.1f}s, "
          f"seed {result['seed']})")
    print(f"method        : {result['method']} - {result['method_name']}")
    print(f"status        : {result['status']}   success={result['success']}")
    print(f"completion    : {result['time']:.2f} s, path {result['path_length']:.2f} m, "
          f"{result['t_steps']} control cycles")
    print(f"final pose    : pos err {result['final_pos_err']*100:.2f} cm, "
          f"heading err {result['final_head_err_deg']:.2f} deg")
    if result["log"]:
        last = result["log"][-1]
        print(f"final speed   : v {last['v']:+.3f} m/s, w {last['w']:+.3f} rad/s")
    print(f"clearances    : targets {result['min_clear_target']:.2f} m, "
          f"static {result['min_clear_static']:.2f} m")
    print(f"collisions    : {len(result['collisions'])}"
          + (f"  {result['collisions'][:3]}" if result["collisions"] else ""))
    print(f"solver        : mean {result['solve_ms_mean']:.1f} ms, "
          f"p95 {result['solve_ms_p95']:.1f} ms, max {result['solve_ms_max']:.1f} ms, "
          f"failures {result['mpc_failures']}")
    print(f"risk exposure : mean {result['risk_overlap_mean']:.2f}, "
          f"max {result['risk_overlap_max']:.2f}, "
          f"shadow area {result['shadow_area_mean']:.1f} m2")
    if result["first_detect"]:
        for name, info in result["first_detect"].items():
            print(f"first detect  : {name} at t={info['t']:.1f} s, range {info['range']:.2f} m")


def run_single(args) -> int:
    scenario = scenarios.get(args.scenario).with_phase(args.phase)
    problems = scenario.validate()
    if problems:
        print("scenario validation warnings:", problems)
    sim = ClosedLoopSimulator(scenario, method=args.method, seed=args.seed,
                              record=bool(args.gif))
    t0 = time.perf_counter()
    result = sim.run(verbose=False)
    print_result(result)
    print(f"wall clock    : {time.perf_counter()-t0:.1f} s")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        payload = {k: v for k, v in result.items() if k != "frames"}
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        print(f"saved         : {args.json}")
    if args.gif:
        from experiments.animate import animate_run
        os.makedirs(os.path.dirname(os.path.abspath(args.gif)), exist_ok=True)
        animate_run(sim, result, args.gif, stride=args.gif_stride)
        print(f"saved         : {args.gif}")
    return 0 if result["success"] else 1


def run_matrix(args) -> int:
    rows = []
    scenario_list = ([scenarios.get(name) for name in args.scenarios]
                     if args.scenarios else scenarios.build_all())
    for scenario in scenario_list:
        for method in args.methods:
            t0 = time.perf_counter()
            result = ClosedLoopSimulator(scenario, method=method, seed=args.seed).run()
            result.pop("frames", None)
            rows.append(result)
            print(f"{scenario.name:20s} {method} {result['status']:10s} "
                  f"t={result['time']:6.1f}s len={result['path_length']:5.2f} "
                  f"clrT={result['min_clear_target']:6.2f} "
                  f"pos={result['final_pos_err']*100:5.1f}cm "
                  f"[{time.perf_counter()-t0:4.1f}s]", flush=True)
    print()
    print(markdown_table(group(rows), ["runs", "success_rate", "collision_rate",
                                       "mean_time", "mean_path_length",
                                       "min_clear_target_mean", "mean_solve_ms"]))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
        print(f"saved         : {args.json}")
    return 0


def run_phase1(args) -> int:
    from planning.docking import DockController
    from experiments.scenarios import Scenario
    scenario = Scenario(name="phase1", description="guide Phase-1 acceptance run",
                        targets=[])
    result = ClosedLoopSimulator(scenario, method="A", seed=0).run()
    dock = DockController(scenarios.get("static_map").config()["robot"])
    print_result(result)
    last = result["log"][-1]
    check = dock.check(np.array([last["x"], last["y"], last["th"]]),
                       np.array([last["v"], last["w"]]), np.array(scenarios.get("static_map").dock))
    print("\nPhase-1 acceptance (guide section 03):")
    print(f"  docking success      : {result['success']}")
    print(f"  position error       : {check['pos_err']*100:.2f} cm  (limit 5.00)  "
          f"{'PASS' if check['pos_ok'] else 'FAIL'}")
    print(f"  heading error        : {check['head_err_deg']:.2f} deg (limit 5.00) "
          f"{'PASS' if check['head_ok'] else 'FAIL'}")
    print(f"  final |v|            : {abs(check['v']):.3f} m/s (limit 0.050) "
          f"{'PASS' if check['speed_ok'] else 'FAIL'}")
    print(f"  final |w|            : {abs(check['w']):.3f} rad/s (limit 0.100) "
          f"{'PASS' if check['yaw_ok'] else 'FAIL'}")
    print(f"  mean / p95 solve time: {result['solve_ms_mean']:.1f} / "
          f"{result['solve_ms_p95']:.1f} ms")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ME4670J occlusion-aware MPC docking")
    parser.add_argument("--scenario", default="static_map")
    parser.add_argument("--method", default="C", choices=["A", "B", "C"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", type=float, default=0.0,
                        help="offset added to every dynamic target schedule (s)")
    parser.add_argument("--json", default=None, help="write the run result to this file")
    parser.add_argument("--gif", default=None, help="render this run to an animated GIF")
    parser.add_argument("--gif-stride", type=int, default=4,
                        help="keep every n-th animation frame")
    parser.add_argument("--matrix", action="store_true",
                        help="run all methods on all scenarios and print a table")
    parser.add_argument("--methods", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--scenarios", nargs="+", default=None)
    parser.add_argument("--list", action="store_true", help="list scenarios and methods")
    parser.add_argument("--phase1", action="store_true", help="Phase-1 acceptance check")
    parser.add_argument("--all-defaults", action="store_true",
                        help="default map, all three methods")
    args = parser.parse_args(argv)

    if args.list:
        for scenario in scenarios.build_all():
            tags = ",".join(scenario.tags)
            print(f"{scenario.name:20s} [{tags}] {scenario.description}")
        print("\nmethods: A=reactive, B=predictive, C=occlusion-aware")
        return 0
    if args.phase1:
        return run_phase1(args)
    if args.all_defaults:
        args.scenarios = ["static_map"]
        args.methods = ["A", "B", "C"]
        return run_matrix(args)
    if args.matrix:
        return run_matrix(args)
    return run_single(args)


if __name__ == "__main__":
    sys.exit(main())
