# Multi-level mission: two policies, priced in watt-hours

House seed 7: 2 floors at [0.0, 3.0] m, joined by a lift (12 s, 0.0743 Wh per transfer). Battery: one 18650 cell, 10.8 Wh.

`motion` is the shortest route; `safe` is the same A* with a clearance term.
Both are driven by the same controller, so the difference is the route.

## Per floor

| level | policy | status | to dock [s] | parked [cm] | planned [m] | energy [Wh] | min clearance [m] |
|---|---|---|---|---|---|---|---|
| 0 | motion | timeout | 61.40 | 5.02 | 4.02 | 0.0368 | 0.142 |
| 0 | safe | docked | 13.90 | 3.35 | 5.07 | 0.0106 | 0.194 |
| 1 | motion | docked | 20.30 | 4.78 | 6.99 | 0.0160 | 0.005 |
| 1 | safe | timeout | 30.70 | 4.99 | 7.41 | 0.0201 | 0.085 |

## Mission total (both floors plus the lift)

| policy | floors [Wh] | lift [Wh] | mission [Wh] | mission time [s] |
|---|---|---|---|---|
| motion | 0.0368, 0.0160 | 0.0743 | 0.1271 | 93.7 |
| safe | 0.0106, 0.0201 | 0.0743 | 0.1050 | 56.6 |

Figures: `results/fig_multilevel_house.png` (3D), `results/fig_multilevel_routes.png`, `results/fig_multilevel_energy.png`.
