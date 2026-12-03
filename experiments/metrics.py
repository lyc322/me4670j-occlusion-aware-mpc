"""Metrics, aggregation and reporting helpers (guide section 06).

The guide asks for: docking success rate, collision rate, completion time, path length,
final pose error, solver latency and solver failures - plus one occlusion-specific
quantity (how much of the predicted path lies inside the hidden-target reachable set).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

NUMERIC_KEYS = ("time", "path_length", "final_pos_err", "final_head_err_deg",
                "min_clear_target", "min_clear_static", "solve_ms_mean", "solve_ms_p95",
                "solve_ms_max", "risk_overlap_mean", "risk_overlap_max",
                "shadow_area_mean", "n_tracks_mean", "mpc_failures")


def _finite(values) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def summarise(rows: list[dict]) -> dict:
    """Aggregate a list of run results that share one (scenario, method) pair."""
    n = len(rows)
    success = [r for r in rows if r["success"]]
    collisions = [r for r in rows if r["status"] == "collision"]
    timeouts = [r for r in rows if r["status"] == "timeout"]
    clear_t = _finite([r["min_clear_target"] for r in rows if r["min_clear_target"] < 1e2])
    out = {
        "runs": n,
        "success_rate": len(success) / n if n else 0.0,
        "collision_rate": len(collisions) / n if n else 0.0,
        "timeout_rate": len(timeouts) / n if n else 0.0,
        "mean_time": float(np.mean([r["time"] for r in success])) if success else float("nan"),
        "mean_time_all": float(np.mean([r["time"] for r in rows])),
        "mean_path_length": float(np.mean([r["path_length"] for r in rows])),
        "mean_final_pos_err": float(np.mean([r["final_pos_err"] for r in success]))
        if success else float("nan"),
        "mean_final_head_err": float(np.mean([r["final_head_err_deg"] for r in success]))
        if success else float("nan"),
        "min_clear_target_mean": float(np.mean(clear_t)) if clear_t.size else float("nan"),
        "min_clear_target_p10": float(np.percentile(clear_t, 10)) if clear_t.size else float("nan"),
        "mean_min_clear_static": float(np.mean([r["min_clear_static"] for r in rows])),
        "mean_risk_overlap": float(np.mean([r["risk_overlap_mean"] for r in rows])),
        "mean_solve_ms": float(np.mean([r["solve_ms_mean"] for r in rows])),
        "p95_solve_ms": float(np.mean([r["solve_ms_p95"] for r in rows])),
        "max_solve_ms": float(np.max([r["solve_ms_max"] for r in rows])),
        "total_solver_failures": int(np.sum([r["mpc_failures"] for r in rows])),
        # speed of the robot at the moment of contact: a crash below ~0.1 m/s means a
        # non-cooperative target walked into a robot that had already stopped
        "collision_speed_mean": float(np.mean([r["collision_speed"] for r in collisions
                                              if r.get("collision_speed") is not None]))
        if collisions else float("nan"),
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

