# The gauntlet house

Seed 3, rooms of a single block so the map is a warren of small
spaces, start and dock forced into opposite corners. 6 people and 5 moving objects,
65 of which cross the robot's route;
mean target speed 0.49 m/s.

| method | status | time [s] | path [m] | collisions | worst clearance [m] | max tracks | solve [ms] |
|---|---|---|---|---|---|---|---|
| A | collision | 17.30 | 9.26 | 1 | 0.20 | 1 | 19.71 |
| B | collision | 17.30 | 9.44 | 1 | -0.01 | 1 | 21.12 |
| C | collision | 23.10 | 7.16 | 1 | -0.02 | 1 | 36.06 |
| D | collision | 22.00 | 9.29 | 1 | 0.08 | 1 | 41.61 |

Figures: `results/fig_gauntlet.png` (four runs on the same house),
`results/fig_gauntlet_load.png` (tracks over time).
