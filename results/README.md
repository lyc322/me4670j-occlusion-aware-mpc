# Results / artefacts

Two experiment versions are kept. **V3 is the main result.**

## V3 (main): randomised, paired, 20 instances

| file | what it is |
|---|---|
| `benchmark_random_runs.csv` | **one row per run** of the V3 benchmark (546 runs: 9 dynamic scenarios x 20 instances x A/B/C + 6 static), with every scalar the report quotes (status, time, clearance, collision speeds, solve / loop latency, slack, near-miss ratio, config hash). |
| `benchmark_random.csv` | the per (scenario, method) aggregate table printed by `experiments.benchmark`. |
| `benchmark_random_D_runs.csv` | one row per run of the D1 evaluation (120 runs: 6 scenarios x 10 instances x C/D). |
| `benchmark_random_6inst.csv` | the earlier 6-instance run (V2), kept for continuity. |
| `ablation_d1.md` / `.json` | the D1 component ablation (C / +stop / +dir / +esc / +yield on two scenes). |
| `fig_random_safety_efficiency.png` | per scenario: mean time vs median clearance, marker size = failure rate. |
| `fig_random_clearance_ecdf.png` | ECDF of the worst clearance per run (left tail = collisions). |

The full `benchmark_random*.json` files (per-step logs, 20-25 MB each) are **not** committed.
Regenerate them with:

```powershell
.venv\Scripts\python.exe -m experiments.benchmark --instances 20
.venv\Scripts\python.exe -m experiments.benchmark --instances 10 --methods C D `
    --scenarios blind_wall1_fast corner corner_fast corner_two general_door general_pillar `
    --out results\benchmark_random_D.json
```

and the compact per-run CSV from any JSON with
`python -m experiments.runs_csv results\benchmark_random.json`.

## V1 (historical baseline, `git tag v1-baseline`)

| file | what it is |
|---|---|
| `benchmark.csv` | the V1 per (scenario, method) aggregate (90 runs, 4 hand-picked phases). |
| `benchmark_summary.json` | the V1 per-run summary + aggregates (this is the file the report's V1 tables quote). |
| `fig_trajectories.png`, `fig_metrics.png`, `fig_speed_envelope.png` | V1 figures (A/B/C trajectories, metrics, speed envelope). |
| `fig_occlusion.png` | the four occlusion quantities at a blind corner. |

## Shared

| file | what it is |
|---|---|
| `phase1_sweep.json`, `fig_phase1_sweep.png` | horizon sweep N = 10...40 on the static docking task. |
| `prediction_under_acceleration.{json,md}`, `fig_prediction_acceleration.png` | what the constant-velocity rollout costs on variable-speed targets (visible samples only). |
| `phase6_3d.{json,md}`, `fig_3d_scene.png` | 3D (MuJoCo) sensor equivalence and the 3D closed loop. |
| `corner_C.gif`, `corner_fast_C.gif` | animations of method C in the L-corner scenes. |

Note on timing: `solve_ms_*` and `loop_ms_*` depend on the machine's power/thermal state
(up to a factor 2.5 on the same code). The V3 run was partly executed while other experiments
were competing for the CPU, so treat its latency columns as an upper bound; the isolated
Phase-1 measurement is 19.8 ms mean / 26.2 ms p95.
