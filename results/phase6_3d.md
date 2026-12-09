# Phase 6 - 3D sensing on the validated controller

Same map, same controller, same seed; the only change is that the LiDAR
measures in a 3D MuJoCo scene instead of the analytic 2D map.
Motion stays planar: this is 3D geometry and 3D sensing, not 3D contact
dynamics.

## Sensor equivalence

| pose | rays | max |dr| [m] | mean |dr| [m] | max |dr| with target [m] |
|---|---|---|---|---|
| (0.60, 0.80, 17 deg) | 180 | 0.00 | 0.00 | 0.00 |
| (2.66, 1.43, 17 deg) | 180 | 0.00 | 0.00 | 0.00 |
| (4.71, 2.06, 17 deg) | 180 | 0.00 | 0.00 | 0.00 |
| (6.81, 2.71, 17 deg) | 180 | 0.00 | 0.00 | 0.00 |
| (6.33, 4.68, 128 deg) | 180 | 0.00 | 0.00 | 0.00 |
| (5.00, 6.40, 0 deg) | 180 | 0.00 | 0.00 | 0.00 |
Worst disagreement: **0.00 cm** without a target, **0.00 cm** with one in view.

## Closed loop

| scenario | method | 2D status | 3D status | 2D time [s] | 3D time [s] | 2D clearance [m] | 3D clearance [m] | 3D pos err [cm] |
|---|---|---|---|---|---|---|---|---|
| static_map | A | docked | docked | 17.90 | 17.90 | 1000.00 | 1000.00 | 4.01 |
| static_map | B | docked | docked | 17.90 | 17.90 | 1000.00 | 1000.00 | 4.01 |
| static_map | C | docked | docked | 22.10 | 22.10 | 1000.00 | 1000.00 | 4.25 |
| crossing | A | docked | docked | 18.50 | 18.50 | 0.01 | 0.01 | 4.02 |
| crossing | B | docked | docked | 18.10 | 18.10 | 0.11 | 0.11 | 3.71 |
| crossing | C | docked | docked | 22.10 | 22.10 | 0.11 | 0.11 | 4.38 |
| corner | A | collision | collision | 13.20 | 13.20 | -0.00 | -0.00 | 337.62 |
| corner | B | docked | docked | 27.60 | 27.60 | 0.03 | 0.03 | 3.34 |
| corner | C | docked | docked | 30.80 | 30.80 | 1.03 | 1.03 | 3.35 |
Status changes between 2D and 3D: **0**

Figure: `results/fig_3d_scene.png`.
