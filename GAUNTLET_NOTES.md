# The gauntlet, and a curve that shows experience helping

Two things the previous studies could not show: a scene that is *hard on purpose*,
and evidence that more experience is actually better rather than a single number.

## The gauntlet house

`simulation/gauntlet.py` builds it and measures its own difficulty. The recipe:

* rooms are single blocks, and doorways are reduced to a spanning tree of the room
  graph (`door_policy="tree"`), so the house is a maze where every route funnels
  through the same doors instead of a hall with shortcuts;
* start and dock are forced into opposite corners, which makes the robot cross the
  whole map;
* up to fourteen things move at once - people on corridor-crossing routes plus
  carts shuttling inside rooms - with delays spread over the robot's own estimated
  travel time, so several of them are in the corridor while it is there;
* the robot's own route is kept clear of furniture, and the start heading is
  aligned with the route (a start heading pointing the wrong way makes the
  controller reverse into a wall, which is a start-state artefact, not difficulty).

Each seed is a maze of 20 single-block rooms with 19 doorways and eleven moving
targets (six people, five objects), 41-65 route segments within 0.7 m of the
robot's own path, mean target speed 0.60 m/s. Four seeds, four controllers:

| seed | A reactive | B predictive | C occlusion-aware | D occlusion + supervisor |
| --- | --- | --- | --- | --- |
| 3 | docked 27.5 s | docked 27.5 s | target collision 10.0 s | target collision 10.0 s |
| 4 | collision 17.3 s | collision 17.3 s | collision 23.1 s | collision 22.0 s |
| 5 | collision 11.0 s | collision 12.7 s | collision 20.2 s | collision 17.1 s |
| 6 | collision 21.1 s | collision 21.1 s | collision 30.1 s | collision 30.2 s |

Sixteen runs, two dockings. The scene is harder than the stack can handle: eleven
targets at 0.6 m/s in a warren of 2 m rooms, with a 3 m LiDAR that only ever holds
one or two tracks at a time, leaves no room for a 0.6 m/s robot to stop. What the
table does show is *where* the naive methods die: A and B are hit at 5-21 s, while
C and D survive 20-30 s on three of the four seeds - they lose later, not never.
Seed 3 is the odd one out, and honestly so: there the maze happened to let the
reactive pair through while C and D were clipped by a mover at 10 s.

That is the answer to "can this stack handle a deliberately hostile house": no,
not yet. The gauntlet is a stress test that currently fails, and the failure mode
(predictive methods last longer but still get hit) is the useful information.

## The learning curve

`experiments/learning_curve.py` fits the same pipeline on 1, 2, 4, 8, 12 and 16
houses and measures the same four unseen houses each time:

| houses | clean | noisy | denoised | constant velocity |
| --- | --- | --- | --- | --- |
| 1 | 59.76 | 57.62 | 57.43 | 39.61 |
| 2 | 53.83 | 55.17 | 53.53 | 39.61 |
| 4 | 40.35 | 43.61 | 42.80 | 39.61 |
| 8 | 31.82 | 39.97 | 37.52 | 39.61 |
| 12 | 28.78 | 39.06 | 35.24 | 39.61 |
| 16 | 29.91 | 39.44 | 36.21 | 39.61 |

Reading it:

* with one house the learned model is **worse** than just assuming constant
  velocity (59.8 against 39.6 cm); by four houses it is level, by eight it is
  clearly ahead. That is what "it is learning" means here - the curve is not flat.
* the clean arm keeps improving to 12 houses and then flattens (28.8, 29.9), which
  looks like the model size, not the data, becoming the limit.
* the noisy arm stops at about the constant-velocity line (39-40 cm): with 3 cm of
  measurement noise the extra experience buys nothing beyond a certain point, and
  the median filter only recovers part of the gap.

## Reproduce

```powershell
.venv\Scripts\python.exe -m experiments.gauntlet_demo
.venv\Scripts\python.exe -m experiments.learning_curve
.venv\Scripts\python.exe -m unittest tests.test_gauntlet -v
```

Figures: `results/fig_gauntlet.png`, `results/fig_gauntlet_load.png`,
`results/fig_learning_curve.png`. Numbers: `results/gauntlet.{json,md}`,
`results/learning_curve.{json,md}`.

## Limits

* The gauntlet is adversarial **by construction**; it is a stress test, not a
  sample of houses. The normal generator's statistics are in
  `results/floorplan_stats.md`.
* Fourteen targets at once is far above the course scenario, and the tracker's 3 m
  range means most of them are never seen.
* The learning curve measures prediction error, not closed-loop success; the
  controller still uses constant velocity internally.
