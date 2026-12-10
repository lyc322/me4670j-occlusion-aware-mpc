# Learning curve: more houses, better prediction

The same pipeline is fitted on 1, 2, 4, 8, 12 and 16 houses and measured on
the same four unseen houses every time. Values are the mean 2 s prediction
error in centimetres.

| training houses | arm | training samples | learned [cm] | constant velocity [cm] |
|---|---|---|---|---|
| 1 | clean | 819 | 59.76 | 39.61 |
| 1 | noisy | 819 | 57.62 | 52.40 |
| 1 | denoised | 819 | 57.43 | 45.23 |
| 2 | clean | 1615 | 53.83 | 39.61 |
| 2 | noisy | 1615 | 55.17 | 52.40 |
| 2 | denoised | 1615 | 53.53 | 45.23 |
| 4 | clean | 3250 | 40.35 | 39.61 |
| 4 | noisy | 3250 | 43.61 | 52.40 |
| 4 | denoised | 3250 | 42.80 | 45.23 |
| 8 | clean | 6497 | 31.82 | 39.61 |
| 8 | noisy | 6497 | 39.97 | 52.40 |
| 8 | denoised | 6497 | 37.52 | 45.23 |
| 12 | clean | 9789 | 28.78 | 39.61 |
| 12 | noisy | 9789 | 39.06 | 52.40 |
| 12 | denoised | 9789 | 35.24 | 45.23 |
| 16 | clean | 13008 | 29.91 | 39.61 |
| 16 | noisy | 13008 | 39.44 | 52.40 |
| 16 | denoised | 13008 | 36.21 | 45.23 |

Figure: `results/fig_learning_curve.png`.
