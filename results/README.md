# Results / artefacts

| file | what it is |
|---|---|
| `benchmark_summary.json` | all 90 runs (per run: scenario, method, phase, status, time, path length, clearance, collision speed, solve latency) plus the per (scenario, method) aggregates. This is the machine-readable version of every number in `REPORT_zh.md`. |
| `benchmark.csv` | the same runs as a flat table, one row per run. |
| `phase1_sweep.json` | horizon sweep N = 10, 15, 20, 25, 30, 40 on the static docking task. |
| `fig_trajectories.png` | A/B/C trajectories in all 9 scenarios (crashes marked with an X, target polylines dotted). |
| `fig_metrics.png` | success rate / collision rate / completion time / minimum clearance per scenario. |
| `fig_speed_envelope.png` | commanded speed of A/B/C in the L-corner scene and the speed profile along the route. |
| `fig_occlusion.png` | the four occlusion quantities at a blind corner: visible / shadow / frontier / reachable set. |
| `fig_phase1_sweep.png` | solve latency vs prediction horizon. |
| `corner_C.gif`, `corner_fast_C.gif` | animations of method C in the L-corner scenes. |

The full `benchmark.json` (14 MB, contains the per-step logs of every run) is **not** committed.
Regenerate it with:

```powershell
.venv\Scripts\python.exe -m experiments.benchmark --phases 0 2 4 6
```

Note on timing: `solve_ms_*` depends on the machine load. Measurements taken while another
process was competing for the CPU show 40-60 ms means and up to 109 ms p95 for the two static
runs; the isolated Phase-1 measurement is 19.8 ms mean / 26.2 ms p95.
