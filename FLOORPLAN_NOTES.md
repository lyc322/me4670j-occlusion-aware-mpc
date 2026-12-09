# Floor-plan learning: polyomino houses and learned behaviours

An extension, not part of the course brief. Every run happens in a **new house**,
generated from blocks the way a Tetris board is tiled; the people and objects in it
move according to the simulator's own motion modes, and the robot has to learn what
they do from observation.

## The generator

`simulation/floorplan.py` covers the 10 x 8 m map with a 5 x 4 grid of 2 x 2 m
blocks and merges blocks into rooms of one, two or three blocks. A room is
therefore a polyomino: a square, a domino, or an L/T/straight shape. Walls are
derived from the partition, so a long wall is several collinear rectangles;
doorways are carved out of those rectangles, and the room graph is checked for
connectivity (extra doors are added until every room is reachable).

A path through an L-shaped room cannot be a straight line, so routines are routed
**block by block**: a BFS inside the room gives the block centres to visit, and the
polyline goes room centre -> block centres -> doorway points -> next room. Routes
that still graze a wall are rejected and re-drawn (`simulation/behaviors.py`),
because `Scenario.validate()` would reject the whole scenario otherwise.

Measured over 40 houses (`results/floorplan_stats.md`):

| metric | value |
| --- | --- |
| valid scenarios | 40 / 40 |
| plannable (sampled) | 12 / 12 |
| rooms per house | 11.4 (9-15) |
| shape share | 40 % square, 44 % domino, 16 % L |
| doorways per house | 19.7 |
| wall rectangles per house | 41.9 |
| room area | 7.05 m2 mean, 4-12 m2 |

The wall count matters: the 2D ray caster pays for every rectangle, and 42 of them
per house is the price of doors and polyomino shapes.

## Behaviours: the simulator's own vocabulary

`simulation/behaviors.py` does not invent a second ontology. A behaviour class is
exactly one of `simulation/dynamic_obstacle.py`'s modes plus the parameter regime
that changes predictability:

| class | simulator arguments |
| --- | --- |
| `loop_steady` | `mode="loop"`, one speed, no pause |
| `loop_pausing` | `mode="loop"` with `pause=1.5` |
| `pingpong_steady` | `mode="pingpong"`, no pause |
| `pingpong_pausing` | `mode="pingpong"` with `pause=2.0` |
| `stop_once` | `mode="stop"`, walks once and parks |
| `object_shuttle` (kind `object`) | `mode="pingpong"`, short shuttle, radius 0.30, 0.15-0.30 m/s |

So any class can be reproduced by hand with `target(...)`, and the classifier's
label names a mode the simulator already documents.

## Three observation arms

Measured on the same trajectories, 8 training houses and 4 unseen houses,
3 298 test samples per arm:

| arm | class accuracy | stays put | constant velocity | learned |
| --- | --- | --- | --- | --- |
| `clean` | 0.90 | 54.52 cm | 39.61 cm | **31.82 cm** |
| `noisy` (3 cm) | 0.45 | 54.52 cm | 52.40 cm | **39.97 cm** |
| `denoised` | 0.51 | 54.52 cm | 45.23 cm | **37.52 cm** |

The third arm is the control group: same noisy positions, then a 5-sample median
filter before differencing. It recovers about a third of what the noise costs and
none of the class accuracy, which says the loss is mostly in the velocity
estimate, not in the labels.

## Where the classes differ

| behaviour class | clean | noisy | denoised |
| --- | --- | --- | --- |
| `stop_once` | 22.65 | 26.68 | 22.88 |
| `object_shuttle` | 20.06 | 30.73 | 28.04 |
| `pingpong_pausing` | 30.65 | 35.60 | 34.32 |
| `loop_pausing` | 31.15 | 38.52 | 37.33 |
| `loop_steady` | 47.18 | 57.24 | 53.80 |
| `pingpong_steady` | 56.85 | 67.00 | 63.55 |

The two steady-motion classes are the hardest: 2 s at 0.55 m/s is more than a
metre of travel, and a straight-line rollout through a doorway turn cannot follow
it. The pausing classes are easier because the target spends time standing still,
where "it stays where it is" is nearly right.

## Noise sweep

| sigma | noisy | denoised | constant velocity |
| --- | --- | --- | --- |
| 0 cm | 40.10 | 40.37 | 40.15 |
| 1 cm | 40.38 | **38.21** | 43.05 |
| 2 cm | 41.70 | **40.48** | 47.48 |
| 3 cm | 42.42 | 42.78 | 52.74 |
| 5 cm | 46.32 | **43.80** | 65.00 |
| 8 cm | 49.70 | **45.76** | 86.16 |

The sweep uses a smaller split (4 training houses, 2 test houses), so its absolute
level is higher than the main table; what matters is the slope. De-noising wins
from about 1 cm of noise upward and is a wash at 0-3 cm, while constant velocity
degrades three times as fast as the learned model at 8 cm.

## Honest limits

* Observations are simulated: Gaussian noise on the position and a median filter.
  The real pipe is LiDAR -> clustering -> Kalman, whose error is correlated in
  time; this study does not reproduce that correlation.
* The learned model is a regressor on a fixed 2 s horizon, not a receding
  trajectory predictor.
* The classes are scripted regimes. Real people switch regimes mid-episode; here
  each target keeps one class for the whole run.
* The house is still a known map. Learning the map itself would be a much larger
  feature.

## Reproduce

```powershell
.venv\Scripts\python.exe -m experiments.floorplan_stats --houses 40
.venv\Scripts\python.exe -m experiments.floorplan_npc_learning
.venv\Scripts\python.exe -m unittest tests.test_floorplan tests.test_behaviors -v
```

Figures: `results/fig_floorplan.png` (one house), `results/fig_floorplan_arms.png`
(arms by class), `results/fig_floorplan_noise.png` (sweep),
`results/fig_floorplan_stats.png` (generator statistics). Per-sample records:
`results/floorplan_npc_learning_samples.csv`, per-house rows:
`results/floorplan_stats.csv`.
