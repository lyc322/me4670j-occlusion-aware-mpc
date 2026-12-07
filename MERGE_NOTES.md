# Merge notes: what came in from the parallel implementation

This repository (`lyc322/me4670j-occlusion-aware-mpc`) and a second local
implementation (`Occlusion-Aware-MPC`, built on the course Phase-1 starter) are
two independent answers to the same brief. Merging them file by file would have
produced two `simulation/`, two `perception/` and two `planning/` trees with no
single source of truth, so the merge kept **this repository as the trunk** and
imported only what it did not already have.

## Kept from this repository (untouched)

Everything that already worked here: the config-driven stack
(`configs/*.yaml`), `simulation/`, `perception/`, `planning/`, the nine
scenarios, `main.py`, the benchmark and metrics, `legacy_phase1/`, the Webots kit,
the CI workflow, the web report and the Chinese report. No existing file changed
behaviour; the new code is additive.

## Added from the other implementation

| file | what it is | why it was missing here |
| --- | --- | --- |
| `simulation/mujoco_scene.py` | the same map as extruded 3D geometry, rays cast in 3D with `mj_ray`, chase-camera rendering | this repository has a Webots kit (`webots/arena.wbt` + controller) but it was never executed: the R2025a installer is Inno Setup 6.4, its silent install blocks with no UI on the development machine, and the available `innoextract` build only supports up to 6.0.5. MuJoCo installs from PyPI with no admin, so the 3D path could actually be run. |
| `simulation/mujoco_lidar.py` | `MuJoCoLidar(Lidar)` — a drop-in that overrides only `scan` | lets the closed loop move to 3D sensing with one line, no changes to the simulator, tracker, MPC or risk model |
| `experiments/phase6_3d.py` | sensor equivalence + A/B/C closed loop with 2D vs 3D sensing + a 3D figure | the 3D phase needed evidence, not just a world file |
| `experiments/prediction_under_acceleration.py` | measurement of what the constant-velocity prediction costs on variable-speed targets, with a constant-speed reference | the scenarios here already support `speeds`, `accel` and `pause`, but nothing measured what that does to the 2 s rollout |
| `tests/test_3d_lidar.py` | 4 tests: 2D/3D agreement with and without a target, scene build, drop-in run | keeps the 3D path honest in CI (skipped when `mujoco` is absent) |
| `requirements-3d.txt` | optional dependency file | so `requirements.txt` and the CI job stay lean |

## Deliberately not merged, and why

| left out | reason |
| --- | --- |
| the other `simulation/`, `perception/`, `planning/` | a second full implementation of the tracker, MPC and risk model. Two copies means two behaviours to keep in sync; this repository's version is the one with configs, tests and CI. |
| its Phase-1 acceptance scripts and dashboard | this repository already covers Phase 1 with `legacy_phase1/`, `experiments/phase1_sweep.py` and `main.py --phase1`. |
| its Webots controller and world generator | `webots/` here already has `arena.wbt`, `build_scene.py` and two controllers. The other version reads its pose from `getSelf()` instead of GPS/compass, which is a reasonable alternative but not an addition. |
| its two reports | this repository has `REPORT_zh.md` plus the Pages report. |
| its per-phase acceptance scripts and animation tooling | `main.py --matrix`, `experiments/benchmark.py` and `experiments/animate.py` cover the same ground. |

## What the ported code proved

**3D sensing** (`results/phase6_3d.md`): over six poses along the route, with and
without a target in view, the 3D rays agree with the 2D ray caster to
**0.000 m** — the rendered scene is the same map, not an approximation of it. The
closed loop therefore reproduces the 2D result exactly in all nine
scenario/method combinations (`static_map` 17.9 s, `crossing` A 18.5 s / B 18.1 s
/ C 22.1 s, `corner` A collides, B docks at 0.031 m clearance, C docks at
1.034 m). The figure is `results/fig_3d_scene.png`.

**Prediction under acceleration** (`results/prediction_under_acceleration.md`).
Method B's 2 s rollout against the truth, four targets on the same lane:

| target | Kalman speed RMSE | const-vel 2 s error | "it stays put" | gain |
| --- | --- | --- | --- | --- |
| constant 0.50 m/s | 0.115 m/s | 43.0 cm | 83.9 cm | **x1.95** |
| accelerating 0.10 -> 0.80 | 0.329 m/s | 50.0 cm | 18.6 cm | **x0.37** |
| braking 0.85 -> 0.08 | 0.169 m/s | 34.0 cm | 37.4 cm | x1.10 |
| stopping 2 s per waypoint | 0.150 m/s | 60.1 cm | 57.7 cm | x0.96 |

The constant-speed case is the one where prediction pays. On an accelerating
target the Kalman velocity lags by 0.33 m/s RMS and the rollout ends up **2.7x
worse than assuming the target does not move**; on braking and stopping targets it
is no better than that baseline. Closed loop, three encounter phases each:
method A collides once on the braking target (2/3 dockings), B and C dock every
time, C paying about 5 s of extra completion time for its margin.

The honest conclusion: the "prediction helps" result is a constant-velocity
result, and the repository's own scenario model (`speeds`, `accel`, `pause`)
already contains the cases where it breaks. Fixing it needs an
acceleration-aware or multiple-model filter, which is not implemented here.

Regenerate both with:

```bash
python -m experiments.phase6_3d
python -m experiments.prediction_under_acceleration
pytest tests/test_3d_lidar.py -q
```

Scope of the 3D path, stated once more because it is easy to over-claim: the
geometry and the sensing are 3D, the **motion is not** — the robot integrates the
same planar differential-drive model, there is no wheel contact and nothing can
tip. Contact dynamics would need the Webots run.
