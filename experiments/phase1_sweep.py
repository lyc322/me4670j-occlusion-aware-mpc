"""Phase-1 study: prediction horizon vs solver latency and docking accuracy.

The guide asks (section 03) to check that
* the NLP is solvable at every control step,
* the solver latency is compatible with the 10 Hz loop,
* the docking acceptance is met,
and to characterise the trade-off between the horizon ``N`` and the solve time.

    python -m experiments.phase1_sweep --horizons 10 15 20 25 30 40
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import scenarios
from simulation.simulator import ClosedLoopSimulator

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MPC horizon sweep (phase 1)")
    parser.add_argument("--horizons", nargs="+", type=int, default=[10, 15, 20, 25, 30, 40])
    parser.add_argument("--scenario", default="static_map")
    parser.add_argument("--method", default="A")
    args = parser.parse_args(argv)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    for n in args.horizons:
        scenario = scenarios.get(args.scenario)
        sim = ClosedLoopSimulator(scenario, method=args.method,
                                  overrides={"mpc": {"N": n}})
        result = sim.run()
        result.pop("log", None)
        result.pop("frames", None)
        rows.append({"N": n, "success": result["success"], "status": result["status"],
                     "time": result["time"], "path_length": result["path_length"],
                     "final_pos_err": result["final_pos_err"],
                     "final_head_err_deg": result["final_head_err_deg"],
                     "solve_ms_mean": result["solve_ms_mean"],
                     "solve_ms_p95": result["solve_ms_p95"],
                     "solve_ms_max": result["solve_ms_max"],
                     "mpc_failures": result["mpc_failures"]})
        print(f"N={n:3d}  {result['status']:8s} t={result['time']:6.2f}s "
              f"pos={result['final_pos_err']*100:5.2f}cm "
              f"head={result['final_head_err_deg']:5.2f}deg "
              f"mean={result['solve_ms_mean']:6.1f}ms p95={result['solve_ms_p95']:6.1f}ms "
              f"fails={result['mpc_failures']}", flush=True)

    out = os.path.join(RESULTS_DIR, "phase1_sweep.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)

    ns = [r["N"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.4))
    axes[0].plot(ns, [r["solve_ms_mean"] for r in rows], "o-", label="mean")
    axes[0].plot(ns, [r["solve_ms_p95"] for r in rows], "s--", label="p95")
    axes[0].set_xlabel("horizon N")
    axes[0].set_ylabel("solve time [ms]")
    axes[0].axhline(100.0, color="#c0392b", ls=":", label="10 Hz budget (100 ms)")
    axes[0].set_title("IPOPT solve time vs horizon")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(ns, [r["final_pos_err"] * 100 for r in rows], "o-", color="#1e8449")
    axes[1].set_xlabel("horizon N")
    axes[1].set_ylabel("final position error [cm]")
    axes[1].axhline(5.0, color="#c0392b", ls=":", label="acceptance 5 cm")
    axes[1].set_title("docking accuracy vs horizon")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "fig_phase1_sweep.png")
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print("saved", out, "and", fig_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
