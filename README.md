# ME4670J Final Project — Occlusion-Aware MPC Docking

[![tests](https://github.com/lyc322/me4670j-occlusion-aware-mpc/actions/workflows/tests.yml/badge.svg)](https://github.com/lyc322/me4670j-occlusion-aware-mpc/actions/workflows/tests.yml)
[![report](https://img.shields.io/badge/report-web%20page-0969da)](https://lyc322.github.io/me4670j-occlusion-aware-mpc/)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![python](https://img.shields.io/badge/python-3.11-3776ab)](requirements.txt)

An occlusion-aware model-predictive controller for a differential-drive robot that has to
dock at a charging station in a 10 m x 8 m indoor map that contains unknown, moving
obstacles — some of which are *hidden* behind walls until the last moment.

Three controllers are implemented and compared on the same simulator, map, sensor model
and docking test:

| method | obstacle memory | velocity | occlusion reasoning |
|---|---|---|---|
| **A** reactive | current LiDAR frame only | frozen at the last observation | none |
| **B** predictive | 0.6–0.8 s of coasting | Kalman-filter constant velocity | none |
| **C** occlusion-aware | 0.6–0.8 s of coasting | Kalman-filter constant velocity | blind-corner speed envelope + clearance potential |

Method **C** is the contribution: on top of B it (i) computes a visibility map of the
known static map, (ii) turns the occluded free space into a hidden-target reachable set,
(iii) caps the speed so that the robot can always stop before a hidden target could
reach its predicted path (the guide's braking law, applied per prediction step) and
(iv) adds a soft clearance potential that pushes the predicted path towards the visible
side of a blind corner.

---

## 1. Layout

```
code/
  configs/            YAML parameters (robot, map, mpc, perception, risk, methods)
  simulation/         world geometry, ray casting, LiDAR, targets, robot, closed loop
  planning/           A* global planner, MPC (CasADi/IPOPT), docking, risk model
  perception/         Kalman filter, tracker (DBSCAN + Hungarian), occlusion analysis
  experiments/        scenarios, benchmark, metrics, figures, GIF, phase-1 sweep
  tests/              unit + integration tests (unittest)
  legacy_phase1/      the untouched Phase-1 starter (original main.py/mpc.py/robot.py)
  main.py             single entry point (single run, matrix, Phase-1 acceptance)
  results/            generated figures, benchmark JSON/CSV
  webots/             optional 3D extension (scene generator + controller)
```

## 2. Setup

Python 3.11 is assumed. From the repository root (this folder):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins what the final project uses (CasADi 3.8.2 + IPOPT, NumPy, SciPy,
Matplotlib, PyYAML, scikit-learn). `legacy_phase1/` keeps its own copy of the original
Phase-1 starter requirements. Everything runs on CPU and headless; no ffmpeg is needed.

What to read first:

* `REPORT_zh.md` - the full Chinese report (models, decisions, results, limitations);
  rendered as a web page: <https://lyc322.github.io/me4670j-occlusion-aware-mpc/>
  (rebuild with `python docs/build_pages.py`);
* `PROJECT_SUMMARY_FOR_REVIEW.md` - a self-contained summary written for an external reviewer;
* `results/README.md` - what each artefact is and how to regenerate it.

## 3. Quick start

```powershell

# list the scenarios and methods
.venv\Scripts\python.exe main.py --list

# one run, method C, L-corner blind-corner scene
.venv\Scripts\python.exe main.py --scenario corner --method C

# the Phase-1 acceptance numbers of the guide (5 cm / 5 deg / 0.05 / 0.1)
.venv\Scripts\python.exe main.py --phase1

# A/B/C on every scenario, one encounter phase
.venv\Scripts\python.exe main.py --matrix

# full benchmark (methods x scenarios x encounter phases) + figures
.venv\Scripts\python.exe -m experiments.benchmark --phases 0 2 4 6
.venv\Scripts\python.exe -m experiments.plot_results
.venv\Scripts\python.exe -m experiments.plot_results --occlusion

# horizon sweep of Phase 1
.venv\Scripts\python.exe -m experiments.phase1_sweep

# animated GIF of one run
.venv\Scripts\python.exe main.py --scenario corner --method C --gif results/corner_C.gif

# unit and integration tests
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Everything runs on CPU, headless, without ffmpeg (animations use the matplotlib
`PillowWriter`).

### 3b. Optional: 3D sensing and the prediction study

Two extras live outside the main matrix. The first needs an extra wheel
(`pip install -r requirements-3d.txt`); both are additive and change no existing
code path.

```powershell
# the same map as extruded 3D geometry in MuJoCo, rays cast in 3D:
# sensor equivalence + A/B/C re-run with 3D sensing + a 3D figure
.venv\Scripts\python.exe -m experiments.phase6_3d

# what the constant-velocity rollout costs when the target changes speed
.venv\Scripts\python.exe -m experiments.prediction_under_acceleration

# the 3D tests (skipped automatically when mujoco is absent)
.venv\Scripts\python.exe -m pytest tests\test_3d_lidar.py -q
```

**Demo clip**: `experiments/mujoco_demo.py` renders the run in 3D with the 3D LiDAR
driving the controller, and orbits the two-floor house. Writes
`results/demo_3d_map.gif` (chase view of `corner_two`, method C) and
`results/demo_3d_house.gif` (orbit), plus a PNG contact sheet for each.

```powershell
.venv\Scripts\python.exe -m experiments.mujoco_demo --scene map
.venv\Scripts\python.exe -m experiments.mujoco_demo --scene house
```

`simulation/mujoco_lidar.py` is a drop-in for `simulation/lidar.py`: it
subclasses it and overrides only `scan`, so the whole closed loop can be moved to
3D sensing with one line. `MERGE_NOTES.md` records where these files came from
and what was deliberately not merged.

### 3c. Floor-plan learning: polyomino houses and learned behaviours

`simulation/floorplan.py` tiles the map with 2 x 2 m blocks and merges them into
rooms of one to three blocks, so a house is a set of polyomino rooms - squares,
dominoes, L and T shapes - with doorways carved between them. It emits an ordinary
`Scenario`, so the planner, MPC, tracker and risk model are untouched.
`simulation/behaviors.py` names behaviour classes after the simulator's own motion
modes (`loop`, `pingpong`, `stop`) plus the parameter regime, and adds moving
objects (a cart shuttling inside a room) next to the people.

```powershell
# generator statistics over 40 houses
.venv\Scripts\python.exe -m experiments.floorplan_stats --houses 40

# learn behaviours on 8 houses, test on 4 unseen ones, three observation arms
.venv\Scripts\python.exe -m experiments.floorplan_npc_learning

# the generator and behaviour tests
.venv\Scripts\python.exe -m unittest tests.test_floorplan tests.test_behaviors -v
```

Across 40 houses every generated scenario validates and every sampled house is
plannable; rooms average 11.4 per house with 40 % squares, 44 % dominoes and 16 %
L-shapes. On the unseen houses the learned predictor reaches 31.8 cm (95 % CI
30.8-32.8) against 39.6 cm for constant velocity and 54.5 cm for a frozen target;
3 cm of measurement noise costs it 8 cm, and a median filter gives back about a
third of that. Details, including the per-class table and a noise sweep, are in
`FLOORPLAN_NOTES.md`.

### 3d. Multi-level houses, battery energy, and two policies

`simulation/multilevel.py` stacks generated plans into a house whose floors are
3 m apart, joined by a lift (a 3 m rise at a sane grade needs ~20 m of run), and
builds the stacked MuJoCo scene. `simulation/energy.py` is a drive model plus a
single 18650 lithium-ion cell with a discharge curve and internal resistance, so a
control sequence becomes watt-hours. `experiments/multilevel_energy.py` drives the
same controller along two policies - least motion and safest - and prices both.

```powershell
.venv\Scripts\python.exe -m experiments.multilevel_energy --seed 7
```

The least-motion route is shorter, but on floor 0 it crawls through a corner for
61 s and its idle draw costs three times what the driving does; the safe route is
1 m longer and finishes 40 % sooner for 17 % less energy (0.1050 Wh against
0.1271 Wh including the lift). Details, and the docking dead band this exposed,
are in `MULTILEVEL_NOTES.md`.

### 3e. The gauntlet, and a learning curve

`simulation/gauntlet.py` builds a house that is hard on purpose: single-block
rooms, doorways reduced to a spanning tree so every route funnels through the same
doors, start and dock forced into opposite corners, and fourteen things moving at
once with delays spread over the robot's own travel time. `experiments/gauntlet_demo.py`
runs the four controllers through it; `experiments/learning_curve.py` fits the
behaviour model on 1 to 16 houses and measures the same unseen houses each time.

```powershell
.venv\Scripts\python.exe -m experiments.gauntlet_demo
.venv\Scripts\python.exe -m experiments.learning_curve
.venv\Scripts\python.exe -m unittest tests.test_gauntlet -v
```

On the gauntlet, methods A and B collide at 17 s while C and D dock with 4-8 cm of
clearance in about 29 s. The learning curve starts *worse* than constant velocity
with one house of experience and crosses it around four houses, then flattens at
twelve. Details and the per-arm table are in `GAUNTLET_NOTES.md`.

### 3f. The trap house: barriers that fire on arrival

`simulation/iwanna.py` times every barrier from the robot's own arrival along its
route, so waiting for a gap does not help - the barrier is where the robot is.
Sweepers oscillate across a corridor, a sliding wall parks across it, a crusher
closes around the arrival point and a late gate cuts the retreat.

```powershell
.venv\Scripts\python.exe -m experiments.iwanna_demo --traps 5
.venv\Scripts\python.exe -m unittest tests.test_iwanna -v
```

On seed 11 nobody survives: A and B die at 4.5 s, C and D at 6.5 s after clearing
the first trap. `IWANNA_NOTES.md` explains the design - including why one-shot
traps were defeated by a faster robot and had to become windows.

### 3g. 3D demos for every feature

`simulation/mujoco_gallery.py` renders the whole project in MuJoCo: scan points,
moving-target cylinders, occluded-region tiles, route dots. `DEMOS.md` lists the
clips; the two entry points are

```powershell
.venv\Scripts\python.exe -m experiments.mujoco_demo --scene map      # one run, chase camera
.venv\Scripts\python.exe -m experiments.mujoco_gallery_demo --scene all  # scan, occlusion, houses, methods
```

`results/demo_scan.gif` shows the LiDAR hits while driving, `demo_occlusion.gif` the
hidden region and its frontier, `demo_floorplan.gif` a polyomino house, and
`demo_methods.png` all six controllers at their own closest encounter. Geometry and
sensing are 3D; the motion is still planar, and every frame says so.

## 4. Where the guide's requirements are implemented

| guide requirement | where |
|---|---|
| 10 x 8 m map, two walls, furniture, dock | `configs/map.yaml`, `simulation/world.py` |
| differential-drive model, `dt = 0.1 s` | `simulation/robot.py` |
| CasADi/IPOPT MPC, horizon `N`, warm start, latency logging | `planning/mpc.py` |
| acceptance: 5 cm / 5 deg / 0.05 m/s / 0.1 rad/s | `planning/docking.py` |
| static map + A* + inflation + shortcut | `planning/global_planner.py` |
| LiDAR 360 deg / 3 m / 180 rays / 10 Hz / 1 cm noise | `simulation/lidar.py`, `simulation/raycast.py` |
| DBSCAN clustering, circle fit, KF tracking, Hungarian association | `perception/tracker.py`, `perception/kalman_filter.py` |
| method A / B / C switch | `configs/methods.yaml`, `simulation/simulator.py` |
| human-like target motion (per-segment speed, accel, pause, sway) | `simulation/dynamic_obstacle.py` |
| 3D geometry + 3D LiDAR (optional) | `simulation/mujoco_scene.py`, `simulation/mujoco_lidar.py` |
| visible / shadow / frontier / reachable set | `perception/occlusion.py` |
| braking law `v_max = sqrt(a^2 tau^2 + 2 a d) - a tau` | `planning/risk_model.py` |
| metrics: success, collision, time, path length, pose error, latency | `experiments/metrics.py` |
| >= 2 blind-corner scenes, no presupposition that C wins | `experiments/scenarios.py` |
| optional Webots extension | `webots/` |

## 5. Results at a glance

Three experiment versions are reported (the report is the source of truth):

* **V1** (`git tag v1-baseline`): 9 scenarios x 4 hand-picked phases = 90 runs.
* **V2**: 7 dynamic scenarios x 6 random instances = 132 runs, paired A/B/C.
* **V3 (main result)**: 9 dynamic scenarios (**7 tuning + 2 unseen maps**) x **20 random instances**
  x 3 controllers = 546 runs. Encounter phase ~ U(0,6) s, target speed scaled by U(0.85,1.15);
  every method runs on the **same instance**, so the comparison is paired.
  `results/benchmark_random.{json,csv}`.

Dynamic aggregate, V3 (180 runs per method, 95 % Wilson interval):

| method | docking success | collisions | mean time | median clearance | p5 clearance |
|---|---|---|---|---|---|
| A reactive | 137/180 = **76.1 %** [69.4, 81.8] | 43 | 19.2 s | 0.50 m | -0.03 m |
| B predictive | 168/180 = **93.3 %** [88.7, 96.1] | 12 | 20.1 s | 0.50 m | -0.01 m |
| C occlusion-aware | 165/180 = **91.7 %** [86.7, 94.9] | 15 | 26.3 s | 0.55 m | -0.01 m |

Paired on the same instances (180 pairs): A->B 6 vs 37 discordant (**p < 0.001**),
**B->C 15 vs 12 (p = 0.70, +5.4 s)**, A->C 15 vs 43 (p < 0.001).

What that means, in one paragraph: prediction is the only statistically significant improvement;
the occlusion layer does **not** beat the predictor on success rate, but it dominates the L-corner
scenes (100 % vs 65-95 % with 3-6x the clearance) and it loses where the corridor leaves no room
to hold - `blind_wall1_fast` (55 % vs 100 %) and the unseen doorway map (80 % vs 100 %).
Two follow-ups attack that: **D1** (true stop + directional commit gating) fixes 2/10 of the
`blind_wall1_fast` failures, and **E / D2** (reachability-driven speed cap + a pre-observation
"stop and look" before narrow openings) fixes both failure scenes (12/20 -> 20/20) at the
price of the L-corner clearance margin.  **F** then mixes the two: reachability risk
everywhere, C's 0.8 m stand-off only while the robot is still blind, and an extra
1.4 m hold plus a mandatory 0.8 s look before narrow openings.  F keeps E's success
(58/60) *and* C's margins (median clearance 0.30 m, p5 +0.03 m) - see `REPORT_zh.md`
8.6b/8.6c/8.6d.
on the traced failure instance D docks where C collides (`tests/test_adaptive.py`).

Two extras, both additive:

* **3D sensing** (MuJoCo): the same map as extruded 3D geometry, rays cast in 3D. Agreement with the
  2D ray caster is exact (max |dr| = 8.9e-16 m) and the 3D closed loop reproduces the 2D result run
  for run (`experiments/phase6_3d.py`, `results/phase6_3d.md`).
* **Prediction under acceleration**: on *visible* samples the constant-velocity rollout is 2.50x
  better than "assume it stays put" on a constant-speed target, 1.63x on an accelerating one,
  1.42x on a braking one, and **0.75x (worse) when the target stops at waypoints**
  (`experiments/prediction_under_acceleration.py`).

Demo animation of method C in the L-corner scene: `results/corner_C.gif`.

## 6. Notes / limitations

* Collision constraints in the NLP are **soft** (slack + linear/quadratic penalty) so a
  solve never becomes infeasible; the caller still receives the solver status and can
  fall back to braking (`simulation/simulator.py`).
* The static map is known, the dynamic obstacles are not: everything the controller
  knows about them comes from the LiDAR, the tracker and the occlusion analysis.
* The occlusion layer assumes a hidden target's speed is at most `risk.v_hidden`; it is
  a safety *heuristic*, not a guarantee. See `REPORT_zh.md` for the discussion.

## 7. License

Released under the [MIT License](LICENSE). The 14 MB per-step benchmark log is attached to the
[latest release](https://github.com/lyc322/me4670j-occlusion-aware-mpc/releases) instead of
living in the git history; `results/benchmark_summary.json` in the repository carries every
number quoted in the report.
