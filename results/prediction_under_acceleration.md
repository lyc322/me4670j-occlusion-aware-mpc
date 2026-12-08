# Prediction cost on variable-speed targets

Method B's 2 s constant-velocity rollout against the truth, on targets
that change speed, with a constant-speed scenario measured the same way as a
reference.  The first `0.6 s` of every track is dropped (Kalman initialisation),
and samples are split by whether the target is actually **visible** from the
robot: while it is occluded the filter is coasting, so its error measures the cost
of driving blind, not the cost of prediction.

## All samples

| scenario | target | samples | visible share | speed RMSE [m/s] | const-vel mean [cm] | p95 [cm] | frozen mean [cm] | gain x |
|---|---|---|---|---|---|---|---|---|
| const_speed | constant speed | 97 | 0.94 | 0.10 | 38.70 | 105.05 | 82.59 | 2.13 |
| speed_up | variable speed | 78 | 0.82 | 0.22 | 69.67 | 163.68 | 84.36 | 1.21 |
| brake_down | variable speed | 115 | 0.91 | 0.16 | 29.29 | 142.02 | 29.49 | 1.01 |
| stop_in_path | variable speed | 92 | 0.75 | 0.15 | 63.61 | 101.81 | 54.19 | 0.85 |
## Only samples where the target is visible (the prediction claim)

| scenario | visible samples | speed RMSE [m/s] | const-vel mean [cm] | median [cm] | p95 [cm] | frozen mean [cm] | gain x |
|---|---|---|---|---|---|---|---|
| const_speed | 91 | 0.02 | 34.99 | 23.29 | 100.66 | 87.57 | 2.50 |
| speed_up | 64 | 0.09 | 56.76 | 30.66 | 181.72 | 92.36 | 1.63 |
| brake_down | 105 | 0.04 | 21.41 | 3.24 | 106.06 | 30.47 | 1.42 |
| stop_in_path | 69 | 0.12 | 64.14 | 63.51 | 99.00 | 47.98 | 0.75 |
## Only samples where the target is occluded (coasting, not prediction)

| scenario | occluded samples | const-vel mean [cm] | frozen mean [cm] | gain x |
|---|---|---|---|---|
| const_speed | 6 | 94.97 | 7.13 | 0.08 |
| speed_up | 14 | 128.71 | 47.79 | 0.37 |
| brake_down | 10 | 111.98 | 19.19 | 0.17 |
| stop_in_path | 23 | 62.01 | 72.84 | 1.17 |
## Closed loop on the variable-speed scenarios

| scenario | method | phases | docked | collisions | worst clearance [m] | mean time [s] |
|---|---|---|---|---|---|---|
| const_speed | A | 3 | 3 | 0 | 0.40 | 17.90 |
| const_speed | B | 3 | 3 | 0 | 0.40 | 17.90 |
| const_speed | C | 3 | 3 | 0 | 0.06 | 23.73 |
| speed_up | A | 3 | 3 | 0 | 1.26 | 17.90 |
| speed_up | B | 3 | 3 | 0 | 1.26 | 17.90 |
| speed_up | C | 3 | 3 | 0 | 0.33 | 22.00 |
| brake_down | A | 3 | 2 | 1 | -0.02 | 14.23 |
| brake_down | B | 3 | 3 | 0 | 0.10 | 18.73 |
| brake_down | C | 3 | 3 | 0 | 0.04 | 24.50 |
| stop_in_path | A | 3 | 3 | 0 | 0.75 | 17.90 |
| stop_in_path | B | 3 | 3 | 0 | 0.75 | 17.90 |
| stop_in_path | C | 3 | 3 | 0 | 0.43 | 22.10 |
Figure: `results/fig_prediction_acceleration.png` (shaded band = target occluded).
