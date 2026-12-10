"""Shared measuring tools for the studies.

The experiments in this repository grew one at a time and each of them had its own
markdown table helper and its own idea of what "error" means.  This module is the
single place for those, so a number means the same thing in every table:

``bootstrap_ci``    a 95 % interval for a mean, resampled - no normality assumed
``error_stats``     mean / p95 / worst for an error vector, in centimetres
``markdown_table``  one renderer, ``columns`` is a list of ``(key, header)``
``csv_rows``        write per-sample records so a reader can re-plot them

Anything that describes a *metric* belongs here; anything that describes a
*scenario* does not.
"""
from __future__ import annotations

import csv
import pathlib

import numpy as np


def bootstrap_ci(values, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Mean and a bootstrapped 95 % interval for it."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(values, size=values.size, replace=True)))
             for _ in range(n_resamples)]
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(lo), float(hi)


def error_stats(errors, digits: int = 2):
    """Mean / p95 / worst of a set of errors, in centimetres."""
    errors = np.asarray(errors, dtype=float) * 100.0
    if errors.size == 0:
        return {"mean_cm": 0.0, "p95_cm": 0.0, "worst_cm": 0.0,
                "ci_low_cm": 0.0, "ci_high_cm": 0.0, "n": 0}
    mean, lo, hi = bootstrap_ci(errors)
    return {"mean_cm": round(float(mean), digits),
            "p95_cm": round(float(np.percentile(errors, 95)), digits),
            "worst_cm": round(float(errors.max()), digits),
            "ci_low_cm": round(lo, digits),
            "ci_high_cm": round(hi, digits),
            "n": int(errors.size)}


def markdown_table(rows, columns, digits: int | str = 2):
    """Render rows as a markdown table; ``columns`` is [(key, header), ...].

    ``digits`` may be an int, or a dict mapping a column key to its own precision.
    """
    def fmt(key, value):
        place = digits.get(key, 2) if isinstance(digits, dict) else digits
        if isinstance(value, float):
            if place is None:
                return f"{value:g}"
            return f"{value:.{place}f}"
        return "-" if value is None else str(value)

    header = "| " + " | ".join(name for _, name in columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = ["| " + " | ".join(fmt(key, row.get(key)) for key, _ in columns) + " |"
            for row in rows]
    return "\n".join([header, sep, *body])


def csv_rows(path, rows, fields):
    """Write records to ``path`` with a stable column order."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def median_filter(values, window: int = 5):
    """Odd-length median filter along the first axis; edges are held."""
    values = np.asarray(values, dtype=float)
    if window <= 1 or values.shape[0] < window:
        return values.copy()
    half = window // 2
    padded = np.pad(values, ((half, half), (0, 0)), mode="edge")
    out = np.empty_like(values)
    for i in range(values.shape[0]):
        out[i] = np.median(padded[i:i + window], axis=0)
    return out


def velocity_from_positions(positions, dt: float, window: int = 5):
    """Central-difference velocity over ``window`` samples (robust to noise)."""
    positions = np.asarray(positions, dtype=float)
    if len(positions) < 2:
        return np.zeros_like(positions)
    step = max(1, min(window, len(positions) - 1))
    vel = np.zeros_like(positions)
    for i in range(len(positions)):
        lo = max(0, i - step // 2)
        hi = min(len(positions) - 1, i + step // 2)
        if hi == lo:
            hi = min(len(positions) - 1, lo + 1)
            lo = max(0, hi - 1)
        vel[i] = (positions[hi] - positions[lo]) / (dt * (hi - lo))
    return vel
