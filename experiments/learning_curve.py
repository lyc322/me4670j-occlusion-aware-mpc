"""Does experience actually help? One curve, three observation arms.

The behaviour study reports one number per arm, which says nothing about whether
the model is improving with data or is already saturated.  This script trains the
same pipeline on 1, 2, 4, 8, 12 and 16 houses and measures the 2 s prediction error
on a fixed set of four unseen houses each time, so the curve is the answer to
"does watching more of the world help?".

The same three arms as ``experiments/floorplan_npc_learning.py`` are measured:
perfect positions, noisy positions, and noisy positions after median filtering.

    python -m experiments.learning_curve
    python -m experiments.learning_curve --quick

Writes ``results/learning_curve.{json,md}`` and ``results/fig_learning_curve.png``.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from experiments.floorplan_npc_learning import ARMS, collect, evaluate, fit_models
from experiments.study_common import markdown_table

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
HOUSE_COUNTS = (1, 2, 4, 8, 12, 16)
TRAIN_SEEDS = tuple(range(16))
TEST_SEEDS = tuple(range(100, 104))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="learning curve over houses")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--npcs", type=int, default=3)
    parser.add_argument("--movers", type=int, default=1)
    args = parser.parse_args(argv)
    counts = (1, 2, 4, 8) if args.quick else HOUSE_COUNTS

    rows, _plans = collect(TRAIN_SEEDS + TEST_SEEDS, npcs=args.npcs, movers=args.movers)
    print(f"  collected {len(rows)} samples over {len(TRAIN_SEEDS) + len(TEST_SEEDS)} houses")

    curve = []
    for count in counts:
        seeds = TRAIN_SEEDS[:count]
        for arm in ARMS:
            train = [r for r in rows if r["arm"] == arm and r["seed"] in seeds]
            test = [r for r in rows if r["arm"] == arm and r["seed"] in TEST_SEEDS]
            if len(train) < 40 or len(test) < 40:
                continue
            models = fit_models(train)
            results, _labels, _pred = evaluate(test, models)
            entry = {
                "houses": count,
                "arm": arm,
                "train_samples": len(train),
                "learned_cm": round(float(np.mean(results["learned"]) * 100), 2),
                "constant_velocity_cm": round(
                    float(np.mean(results["constant_velocity"]) * 100), 2),
                "frozen_cm": round(float(np.mean(results["frozen"]) * 100), 2),
            }
            curve.append(entry)
            print(f"  {count:2d} houses  {arm:9s} learned {entry['learned_cm']:6.2f} cm "
                  f"(cv {entry['constant_velocity_cm']:6.2f})")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "learning_curve.json").write_text(
        json.dumps({"counts": list(counts), "curve": curve}, indent=2), encoding="utf-8")

    plot_curve(curve, RESULTS / "fig_learning_curve.png")

    (RESULTS / "learning_curve.md").write_text(
        "# Learning curve: more houses, better prediction\n\n"
        "The same pipeline is fitted on 1, 2, 4, 8, 12 and 16 houses and measured on\n"
        "the same four unseen houses every time. Values are the mean 2 s prediction\n"
        "error in centimetres.\n\n"
        + markdown_table(curve, columns=[
            ("houses", "training houses"), ("arm", "arm"),
            ("train_samples", "training samples"),
            ("learned_cm", "learned [cm]"),
            ("constant_velocity_cm", "constant velocity [cm]")])
        + "\n\nFigure: `results/fig_learning_curve.png`.\n",
        encoding="utf-8")
    print(f"wrote {RESULTS / 'learning_curve.json'}")
    print(f"wrote {RESULTS / 'learning_curve.md'}")
    return 0


def plot_curve(curve, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"clean": "#1f6feb", "noisy": "#cf222e", "denoised": "#2da44e"}
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for arm in ARMS:
        points = sorted([c for c in curve if c["arm"] == arm],
                        key=lambda c: c["houses"])
        if not points:
            continue
        ax.plot([p["houses"] for p in points], [p["learned_cm"] for p in points],
                "o-", color=colors[arm], label=f"{arm} observations")
    cv = [c for c in curve if c["arm"] == "clean"]
    if cv:
        ax.axhline(cv[0]["constant_velocity_cm"], color="#57606a", ls=":",
                   label="constant velocity")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({c["houses"] for c in curve}))
    ax.set_xticklabels([str(v) for v in sorted({c["houses"] for c in curve})])
    ax.set_xlabel("houses of experience")
    ax.set_ylabel("2 s prediction error on unseen houses (cm)")
    ax.set_title("More houses, smaller error - and the noisy arm still pays", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
