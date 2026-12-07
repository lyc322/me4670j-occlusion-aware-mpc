# Prediction cost on variable-speed targets

Method B's 2 s constant-velocity rollout against the truth, on targets
that change speed, with a constant-speed scenario measured the same way as a
reference.

## Prediction

| scenario | target | samples | speed RMSE [m/s] | const-vel 2 s error [cm] | p95 [cm] | frozen 2 s error [cm] | gain x | changing steps |
|---|---|---|---|---|---|---|---|---|
| const_speed | constant speed | 104 | 0.12 | 42.98 | 111.01 | 83.85 | 1.95 | 2 |
| speed_up | variable speed | 37 | 0.33 | 50.01 | 167.64 | 18.56 | 0.37 | 0 |
| brake_down | variable speed | 122 | 0.17 | 34.02 | 152.35 | 37.43 | 1.10 | 18 |
| stop_in_path | variable speed | 99 | 0.15 | 60.11 | 100.96 | 57.70 | 0.96 | 8 |
## Closed loop on the variable-speed scenarios

| scenario | method | phases | docked | collisions | worst clearance [m] | mean time [s] |
|---|---|---|---|---|---|---|
| const_speed | A | 3 | 3 | 0 | 0.40 | 17.90 |
| const_speed | B | 3 | 3 | 0 | 0.40 | 17.90 |
| const_speed | C | 3 | 3 | 0 | 0.06 | 23.73 |
| speed_up | A | 3 | 3 | 0 | 2.12 | 17.90 |
| speed_up | B | 3 | 3 | 0 | 2.12 | 17.90 |
| speed_up | C | 3 | 3 | 0 | 1.99 | 22.10 |
| brake_down | A | 3 | 2 | 1 | -0.02 | 14.23 |
| brake_down | B | 3 | 3 | 0 | 0.10 | 18.73 |
| brake_down | C | 3 | 3 | 0 | 0.04 | 24.50 |
| stop_in_path | A | 3 | 3 | 0 | 0.75 | 17.90 |
| stop_in_path | B | 3 | 3 | 0 | 0.75 | 17.90 |
| stop_in_path | C | 3 | 3 | 0 | 0.43 | 22.10 |
Figure: `results/fig_prediction_acceleration.png`.
