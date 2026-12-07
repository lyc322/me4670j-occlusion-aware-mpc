# Phase 6 - 3D sensing on the validated controller

Same map, same controller, same seed; the only change is that the LiDAR
measures in a 3D MuJoCo scene instead of the analytic 2D map.
Motion stays planar: this is 3D geometry and 3D sensing, not 3D contact
dynamics.

## Sensor equivalence

| pose | rays | max |dr| [m] | mean |dr| [m] | max |dr| with target [m] |
|---|---|---|---|---|
| (0.60, 0.80, 17 deg) | 180 | 0.000 | 0.000 | 0.000 |
| (2.66, 1.43, 17 deg) | 180 | 0.000 | 0.000 | 0.000 |
| (4.71, 2.06, 17 deg) | 180 | 0.000 | 0.000 | 0.000 |
| (6.81, 2.71, 17 deg) | 180 | 0.000 | 0.000 | 0.000 |
| (6.33, 4.68, 128 deg) | 180 | 0.000 | 0.000 | 0.000 |
| (5.00, 6.40, 0 deg) | 180 | 0.000 | 0.000 | 0.000 |
Worst disagreement: **0.00 cm** without a target, **0.00 cm** with one in view.

## Closed loop

| scenario | method | 2D status | 3D status | 2D time [s] | 3D time [s] | 2D clearance [m] | 3D clearance [m] | 3D pos err [cm] |
|---|---|---|---|---|---|---|---|---|
| static_map | A | docked | docked | 17.900 | 17.900 | 1000.000 | 1000.000 | 4.010 |
| static_map | B | docked | docked | 17.900 | 17.900 | 1000.000 | 1000.000 | 4.010 |
| static_map | C | docked | docked | 22.100 | 22.100 | 1000.000 | 1000.000 | 4.250 |
| crossing | A | docked | docked | 18.500 | 18.500 | 0.006 | 0.006 | 4.020 |
| crossing | B | docked | docked | 18.100 | 18.100 | 0.108 | 0.108 | 3.710 |
| crossing | C | docked | docked | 22.100 | 22.100 | 0.107 | 0.107 | 4.380 |
| corner | A | collision | collision | 13.200 | 13.200 | -0.002 | -0.002 | 337.620 |
| corner | B | docked | docked | 27.600 | 27.600 | 0.031 | 0.031 | 3.340 |
| corner | C | docked | docked | 30.800 | 30.800 | 1.034 | 1.034 | 3.350 |
Status changes between 2D and 3D: **0**

Figure: `results/fig_3d_scene.png`.
