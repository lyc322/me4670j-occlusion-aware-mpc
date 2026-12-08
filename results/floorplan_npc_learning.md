# Floor-plan learning: NPC routines across procedurally generated houses

Train: houses [0, 1, 2, 3, 4, 5, 6, 7], 4985 samples. Test: unseen houses [100, 101, 102, 103], 2486 samples.
Archetype classification accuracy on the unseen houses: **97.4 %** with all features, 39.1 % with velocity and acceleration removed (so it is reading the routine, not only the speed).

Prediction target: where the NPC will be 2 s later. Features are
layout-invariant (velocity, acceleration, room-local position, door bearing,
elapsed time), so the model has no way to memorise a particular house.

## What the model learns about the routines

| archetype | samples | mean speed [m/s] | std | standing still |
|---|---|---|---|---|
| commuter | 832 | 0.54 | 0.06 | 0% |
| patroller | 1461 | 0.62 | 2.76 | 0% |
| wanderer | 1664 | 0.81 | 3.38 | 0% |
| loiterer | 1028 | 0.46 | 2.77 | 30% |

## Prediction error, by archetype (unseen houses)

| archetype | stays put [cm] | constant velocity [cm] | learned [cm] |
|---|---|---|---|
| commuter | 71.5 | 77.0 | 62.1 |
| patroller | 96.8 | 98.8 | 70.5 |
| wanderer | 116.4 | 150.6 | 94.3 |
| loiterer | 61.9 | 71.7 | 47.0 |

## Prediction error, by motion regime

| regime | stays put [cm] | constant velocity [cm] | learned [cm] |
|---|---|---|---|
| steady | 82.3 | 72.5 | 65.0 |
| changing speed | 144.2 | 449.8 | 114.8 |

## Overall

| all | stays put [cm] | constant velocity [cm] | learned [cm] |
|---|---|---|---|
| all | 86.7 | 99.7 | 68.6 |

Figures: `results/fig_floorplan.png` (one generated house with its NPC
routes) and `results/fig_floorplan_errors.png`.
