"""Figures for the randomised (V2) benchmark: safety-efficiency and clearance ECDF.

    python -m experiments.plot_random [results/benchmark_random.json]

Outputs ``results/fig_random_safety_efficiency.png`` and
``results/fig_random_clearance_ecdf.png``.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
METHOD_COLOUR = {"A": "#cf222e", "B": "#d29922", "C": "#1a7f37"}
METHOD_NAME = {"A": "A reactive", "B": "B predictive", "C": "C occlusion-aware"}
MARKER = {"A": "o", "B": "s", "C": "^"}


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = pathlib.Path(argv[0] if argv else RESULTS / "benchmark_random.json")
    rows = json.load(open(path, encoding="utf-8"))
    rows = [r for r in rows if "static" not in r["scenario"]]

    groups = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["method"]), []).append(row)

    # ------------------------------------------------ safety vs efficiency, per scenario
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    for (scenario, method), rs in sorted(groups.items()):
        ok = [r for r in rs if r["success"]]
        time = float(np.mean([r["time"] for r in ok])) if ok else float("nan")
        clear = float(np.median([r["min_clear_target"] for r in rs
                                 if r["min_clear_target"] < 1e2]))
        fail = 1.0 - len(ok) / len(rs)
        ax.scatter(time, clear, marker=MARKER[method], s=70 + 420 * fail,
                   color=METHOD_COLOUR[method], edgecolor="black", linewidth=0.7,
                   zorder=3)
    for method in "ABC":
        ax.scatter([], [], marker=MARKER[method], s=80, color=METHOD_COLOUR[method],
                   edgecolor="black", linewidth=0.7, label=METHOD_NAME[method])
    # connect the three methods of each scenario with a thin guide line
    for scenario in sorted({sc for sc, _ in groups}):
        pts = [(np.mean([r["time"] for r in groups[(scenario, m)] if r["success"]]),
                np.median([r["min_clear_target"] for r in groups[(scenario, m)]
                           if r["min_clear_target"] < 1e2]))
               for m in "ABC" if (scenario, m) in groups]
        pts = [(t, c) for t, c in pts if np.isfinite(t) and np.isfinite(c)]
        if len(pts) > 1:
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color="#8c959f",
                    lw=0.8, ls=":", zorder=1)
        t_last, c_last = pts[-1]
        ax.annotate(scenario, (t_last, c_last), textcoords="offset points",
                    xytext=(6, 4), fontsize=7, color="#57606a")
    ax.axhline(0.0, color="#57606a", lw=1.0, ls="--")
    ax.set_xlabel("mean completion time of successful runs [s]")
    ax.set_ylabel("median minimum clearance to a target [m]")
    ax.set_title("V2 randomised benchmark (7 scenarios x 6 instances)\n"
                 "marker size = failure rate; dotted line joins A-B-C for one scenario",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out1 = RESULTS / "fig_random_safety_efficiency.png"
    fig.savefig(out1, dpi=140)
    plt.close(fig)

    # ------------------------------------------------ clearance ECDF
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for method in "ABC":
        values = np.sort(np.array([r["min_clear_target"] for r in rows
                                   if r["method"] == method and r["min_clear_target"] < 1e2]))
        if not values.size:
            continue
        ax.step(values, np.arange(1, values.size + 1) / values.size, where="post",
                color=METHOD_COLOUR[method], lw=1.8, label=METHOD_NAME[method])
    ax.axvline(0.0, color="#57606a", lw=1.0, ls="--")
    ax.axvline(0.2, color="#57606a", lw=0.8, ls=":")
    ax.text(0.21, 0.55, "near-miss\nthreshold 0.2 m", fontsize=7, color="#57606a")
    ax.set_xlabel("minimum surface clearance per run [m]")
    ax.set_ylabel("empirical CDF")
    ax.set_title("V2: distribution of the worst clearance (left tail = collisions)",
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out2 = RESULTS / "fig_random_clearance_ecdf.png"
    fig.savefig(out2, dpi=140)
    plt.close(fig)
    print(f"saved {out1}")
    print(f"saved {out2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
