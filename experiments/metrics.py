"""Metrics: the acceptance numbers, per-scenario summaries and paired statistics.

Two things here are deliberately more careful than a plain success-rate table
(see ``Robotics_MPC_Next_Steps.md``, P1/P2):

* every rate is reported with a 95 % **Wilson** interval, because 4/4 and 12/14 are
  not the same evidence and a bare percentage hides that;
* per-instance outcomes are kept, so methods can be compared **paired** (same map,
  same target schedule, same noise seed) with a McNemar-style count of the
  discordant pairs instead of comparing two independent proportions.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np


def _finite(values) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for k successes out of n (no normal approximation)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def summarise(rows: list[dict]) -> dict:
    """Aggregate a list of run results that share one (scenario, method) pair."""
    n = len(rows)
    success = [r for r in rows if r["success"]]
    collisions = [r for r in rows if r["status"] == "collision"]
    timeouts = [r for r in rows if r["status"] == "timeout"]
    clear_t = _finite([r["min_clear_target"] for r in rows if r["min_clear_target"] < 1e2])
    succ_lo, succ_hi = wilson_interval(len(success), n)
    coll_lo, coll_hi = wilson_interval(len(collisions), n)
    out = {
        "runs": n,
        "success_rate": len(success) / n if n else 0.0,
        "success_ci_low": succ_lo,
        "success_ci_high": succ_hi,
        "collision_rate": len(collisions) / n if n else 0.0,
        "collision_ci_low": coll_lo,
        "collision_ci_high": coll_hi,
        "timeout_rate": len(timeouts) / n if n else 0.0,
        "mean_time": float(np.mean([r["time"] for r in success])) if success else float("nan"),
        "time_all_mean": float(np.mean([r["time"] for r in rows])) if rows else float("nan"),
        "mean_time_all": float(np.mean([r["time"] for r in rows])),
        "mean_path_length": float(np.mean([r["path_length"] for r in rows])),
        "mean_final_pos_err": float(np.mean([r["final_pos_err"] for r in success]))
        if success else float("nan"),
        "mean_final_head_err": float(np.mean([r["final_head_err_deg"] for r in success]))
        if success else float("nan"),
        "min_clear_target_mean": float(np.mean(clear_t)) if clear_t.size else float("nan"),
        "min_clear_target_median": float(np.median(clear_t)) if clear_t.size else float("nan"),
        "min_clear_target_p10": float(np.percentile(clear_t, 10)) if clear_t.size else float("nan"),
        "min_clear_target_p5": float(np.percentile(clear_t, 5)) if clear_t.size else float("nan"),
        "min_clear_target_min": float(np.min(clear_t)) if clear_t.size else float("nan"),
        "mean_min_clear_static": float(np.mean([r["min_clear_static"] for r in rows])),
        "mean_risk_overlap": float(np.mean([r["risk_overlap_mean"] for r in rows])),
        "mean_near_miss_ratio": float(np.mean([r.get("near_miss_ratio", 0.0) for r in rows])),
        "mean_solve_ms": float(np.mean([r["solve_ms_mean"] for r in rows])),
        "p95_solve_ms": float(np.mean([r["solve_ms_p95"] for r in rows])),
        "max_solve_ms": float(np.max([r["solve_ms_max"] for r in rows])),
        "mean_loop_ms": float(np.mean([r.get("loop_ms_mean", np.nan) for r in rows])),
        "p95_loop_ms": float(np.mean([r.get("loop_ms_p95", np.nan) for r in rows])),
        "p99_loop_ms": float(np.mean([r.get("loop_ms_p99", np.nan) for r in rows])),
        "mean_deadline_miss_ratio": float(np.mean([r.get("deadline_miss_ratio", 0.0)
                                                   for r in rows])),
        "mean_slack_dyn_max": float(np.nanmean([r.get("slack_dyn_max", np.nan) for r in rows])),
        "mean_slack_steps": float(np.mean([r.get("slack_dyn_steps", 0) for r in rows])),
        "total_solver_failures": int(np.sum([r["mpc_failures"] for r in rows])),
        # speed of the robot at the moment of contact: a crash below ~0.1 m/s means a
        # non-cooperative target walked into a robot that had already stopped
        "collision_speed_mean": float(np.mean([r["collision_speed"] for r in collisions
                                              if r.get("collision_speed") is not None]))
        if collisions else float("nan"),
        "collision_rel_speed_mean": float(np.mean(
            [r["collision_rel_speed"] for r in collisions
             if r.get("collision_rel_speed") is not None])) if collisions else float("nan"),
        "collisions_while_stopped": int(sum(
            1 for r in collisions
            if r.get("collision_speed") is not None and r["collision_speed"] < 0.15)),
    }
    return out


def group(rows: list[dict]) -> dict[tuple[str, str], dict]:
    grouped: dict[tuple[str, str], list] = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["method"]), []).append(row)
    return {key: summarise(value) for key, value in grouped.items()}


def paired_compare(rows: list[dict], method_a: str = "B", method_b: str = "C") -> dict:
    """McNemar-style paired comparison of two methods on the same instances.

    ``rows`` must carry an ``instance`` id; the comparison uses only instances where
    both methods ran.  Returns the conditional-logit style counts and a two-sided
    exact binomial p-value on the discordant pairs (no continuity correction).
    """
    by_key: dict[tuple[str, object], dict[str, dict]] = {}
    for row in rows:
        key = (row["scenario"], row.get("instance", row.get("phase")))
        by_key.setdefault(key, {})[row["method"]] = row
    both = [pair for pair in by_key.values() if method_a in pair and method_b in pair]
    a_win_b_fail = sum(1 for pair in both
                       if pair[method_a]["success"] and not pair[method_b]["success"])
    b_win_a_fail = sum(1 for pair in both
                       if pair[method_b]["success"] and not pair[method_a]["success"])
    discordant = a_win_b_fail + b_win_a_fail
    if discordant == 0:
        p_value = 1.0
    else:
        # two-sided exact binomial test at p = 0.5
        k = min(a_win_b_fail, b_win_a_fail)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) / 2.0 ** discordant
        p_value = min(1.0, 2.0 * tail)
    paired = [pair for pair in both if pair[method_a]["success"] or pair[method_b]["success"]]
    return {
        "pairs": len(both),
        "a_win_b_fail": a_win_b_fail,
        "b_win_a_fail": b_win_a_fail,
        "p_value": p_value,
        "time_diff_mean_s": (
            float(np.mean([pair[method_b]["time"] - pair[method_a]["time"]
                           for pair in paired])) if paired else float("nan")),
        "clearance_diff_mean_m": (
            float(np.mean([pair[method_b]["min_clear_target"]
                           - pair[method_a]["min_clear_target"] for pair in paired]))
            if paired else float("nan")),
    }


def markdown_table(summary: dict, columns: list[str] | None = None,
                   float_fmt: str = "{:.2f}") -> str:
    columns = columns or ["runs", "success_rate", "collision_rate", "mean_time",
                          "mean_path_length", "mean_final_pos_err",
                          "min_clear_target_mean", "mean_solve_ms"]
    header = "| scenario | method | " + " | ".join(columns) + " |"
    sep = "|" + "---|" * (len(columns) + 2)
    lines = [header, sep]
    for (scenario, method), stats in sorted(summary.items()):
        cells = []
        for col in columns:
            value = stats.get(col, float("nan"))
            cells.append(float_fmt.format(value) if isinstance(value, float) else str(value))
        lines.append(f"| {scenario} | {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save(rows: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


def load(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class Phase1Metrics:
    """The acceptance numbers of Phase 1 (guide section 03)."""
    docked: bool
    time: float
    final_pos_err: float
    final_head_err_deg: float
    final_v: float
    final_w: float
    mean_solve_ms: float
    p95_solve_ms: float
    max_solve_ms: float
    path_length: float

    def acceptance(self, pos_tol=0.05, head_tol_deg=5.0, speed_tol=0.05,
                   yaw_tol=0.1) -> dict:
        return {
            "docked": self.docked,
            "pos_ok": self.final_pos_err < pos_tol,
            "heading_ok": self.final_head_err_deg < head_tol_deg,
            "speed_ok": abs(self.final_v) < speed_tol,
            "yaw_ok": abs(self.final_w) < yaw_tol,
        }
