# Multi-level houses, battery energy, and two policies

Three additions on top of the 3D sensing and floor-plan work, all additive:

| file | what it is |
| --- | --- |
| `simulation/multilevel.py` | stacks generated floor plans into a multi-floor house, joins the floors with a lift, adds pillars, and builds the stacked MuJoCo scene (`MultiLevelScene`). |
| `simulation/energy.py` | a drive model and a single 18650 lithium-ion cell: discharge curve, internal resistance, efficiency against operating point. Turns a control sequence into watt-hours. |
| `experiments/multilevel_energy.py` | two planning policies (least motion, safest), both driven by the same controller, priced in seconds and watt-hours, plus a 3D render of the house. |

## What "multi-level" means here

Each floor is an ordinary 4 x 3 plan with its own walls, furniture, start and
dock. The floors are 3 m apart and the **only** way between them is a lift. That
constraint is the point: a robot on level 0 cannot use level 1's free space, and
level 1's obstacles are invisible (and irrelevant) to it.

The lift is modelled as a task node with a cost, not as drivable space:
`DriveModel.climb_energy_wh()` charges `m g h / eta` (0.0743 Wh for 5 kg, 3 m,
55 % efficiency) and `Lift.travel_s` charges 12 s. A ramp was rejected on purpose:
a 3 m rise at a sane 15 % grade needs 20 m of run, which does not fit in a 10 x 8 m
house. Indoor delivery robots take the lift.

## The energy model

`simulation/energy.py` separates the two layers that decide consumption:

* mechanical: rolling resistance, aerodynamic drag, the cost of climbing, and a
  small skid-steer yaw term;
* electrical: motor and gearbox efficiency against the operating point, plus the
  2 W that the electronics draw whether the robot moves or not.

The cell is a 3.0 Ah, 10.8 Wh 18650 with a six-point discharge curve and 50 mOhm
of internal resistance, so the *same* mechanical power costs more current as the
state of charge falls. Energy is integrated as `P dt` with `I = (Vocv - sqrt(Vocv^2
- 4 R P)) / (2 R)`, which is the quadratic solution rather than the naive `P / V`.

The consequence that shows up in the results: at 2 W of idle draw, a route that
keeps the robot moving is cheaper than a shorter route where the controller spends
time fighting a corner.

## What the two policies found (seed 7, two floors)

| level | policy | status | to dock | idle | drive | total |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | motion | timeout | 61.4 s | 0.0341 Wh | 0.0027 Wh | 0.0368 Wh |
| 0 | safe | docked | 13.9 s | 0.0077 Wh | 0.0028 Wh | 0.0106 Wh |
| 1 | motion | docked | 20.3 s | 0.0113 Wh | 0.0047 Wh | 0.0160 Wh |
| 1 | safe | timeout | 30.7 s | 0.0171 Wh | 0.0031 Wh | 0.0201 Wh |

Mission totals, both floors plus the lift: **motion 0.1271 Wh / 93.7 s**, **safe
0.1050 Wh / 56.6 s**.

The drive energy is nearly identical across policies (2.7-4.7 mWh) - what differs
is how long each route keeps the robot busy. The least-motion route on floor 0 hugs
its corner so tightly that the controller crawls through it for 61 s, and the idle
draw alone (0.034 Wh) costs three times what the driving does. The safest route is
longer by 1 m and 40 % faster.

Two honest caveats:

* Each floor is one closed-loop episode. The simulator does not swap maps
  mid-run, so the lift is charged as a cost and a time, not driven.
* This controller parks 5.0-5.6 cm short of the end of its reference and then holds
  zero control, while its docking acceptance needs under 5.0 cm, so the formal
  `docked` status flips on a hair. Energy and time are therefore measured to the
  closest approach to the dock, and the status column is reported as it is rather
  than massaged. That dead band is a property of the MPC's terminal behaviour, not
  of either policy, and it is the one thing here worth fixing upstream.

## Reproduce

```powershell
.venv\Scripts\python.exe -m experiments.multilevel_energy --seed 7
.venv\Scripts\python.exe -m unittest tests.test_multilevel tests.test_energy -v
```

Figures: `results/fig_multilevel_house.png` (stacked floors and lift shaft),
`results/fig_multilevel_routes.png` (both floors, both policies),
`results/fig_multilevel_energy.png` (energy, time, clearance).
