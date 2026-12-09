# Behaviour learning across polyomino houses

Train: houses [0, 1, 2, 3, 4, 5, 6, 7]. Test: unseen houses [100, 101, 102, 103].
Rooms are polyominoes of one to three blocks, so both size and shape vary;
each house also contains a moving object. Behaviour classes are the
simulator's own motion modes, named in `simulation/behaviors.py`.

## Observation arms

| arm | test samples | class accuracy | stays put [cm] | constant velocity [cm] | learned [cm] | learned CI low | learned CI high |
|---|---|---|---|---|---|---|---|
| clean | 3298 | 0.90 | 54.52 | 39.61 | 31.82 | 30.84 | 32.84 |
| noisy | 3298 | 0.45 | 54.52 | 52.40 | 39.97 | 38.97 | 40.98 |
| denoised | 3298 | 0.51 | 54.52 | 45.23 | 37.52 | 36.54 | 38.49 |

`clean` is the upper bound with perfect positions; `noisy` differences
positions with 3 cm Gaussian noise per axis; `denoised` runs a
5-sample median filter over the same noisy positions first.

## Error by behaviour class (learned predictor, unseen houses)

| behaviour class | clean [cm] | noisy [cm] | denoised [cm] |
|---|---|---|---|
| loop_steady | 47.18 | 57.24 | 53.80 |
| loop_pausing | 31.15 | 38.52 | 37.33 |
| pingpong_steady | 56.85 | 67.00 | 63.55 |
| pingpong_pausing | 30.65 | 35.60 | 34.32 |
| stop_once | 22.65 | 26.68 | 22.88 |
| object_shuttle | 20.06 | 30.73 | 28.04 |

## Noise sweep

| noise sigma [cm] | arm | learned [cm] | constant velocity [cm] |
|---|---|---|---|
| 0.00 | noisy | 40.10 | 40.15 |
| 0.00 | denoised | 40.37 | 39.83 |
| 1.00 | noisy | 40.38 | 43.05 |
| 1.00 | denoised | 38.21 | 41.33 |
| 2.00 | noisy | 41.70 | 47.48 |
| 2.00 | denoised | 40.48 | 43.34 |
| 3.00 | noisy | 42.42 | 52.74 |
| 3.00 | denoised | 42.78 | 45.54 |
| 5.00 | noisy | 46.32 | 65.00 |
| 5.00 | denoised | 43.80 | 50.20 |
| 8.00 | noisy | 49.70 | 86.16 |
| 8.00 | denoised | 45.76 | 58.33 |

Figures: `results/fig_floorplan.png` (one house),
`results/fig_floorplan_arms.png` (arms by behaviour),
`results/fig_floorplan_noise.png` (noise sweep).
