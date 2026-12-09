# The trap house: barriers that fire when the robot arrives

`simulation/iwanna.py` builds a serpentine corridor and plants barriers **timed to
the robot's own arrival**. An ordinary moving target runs on its own clock, so a
lucky robot can pass before it; these do not. The barrier's start time comes from
the route length to its position, so waiting for a gap does not help - the barrier
is where the robot is. That is the honest version of the "I Wanna Be The Guy"
cruelty: the level punishes the move you were always going to make.

## The corridor, and why it is a corridor

The map is three runs of 1.6 m wide corridor joined at alternating ends, 28.5 m
from start to dock. It is hand-built rather than generated, for a geometric reason:
a circle target must keep its own radius clear of a wall, so a barrier can only
block a passage that is narrow enough for that. In 2 m rooms no legal barrier spans
the room; in a 1.6 m corridor a radius-0.28 block leaves about three centimetres at
each side, which is impassable for a 0.34 m wide robot.

## What is planted

| kind | what it is | simulator terms |
| --- | --- | --- |
| `sweeper` | a block oscillating across the corridor at 1.2 m/s | `mode="pingpong"`, radius 0.32, opens 2.5 s before the fast arrival |
| `sliding_wall` | a large slow block that parks across the corridor | `mode="stop"`, radius 0.40 |
| `crusher` | a block closing towards the arrival point and back | `mode="pingpong"`, radius 0.28, `pause=0.2` |
| `late_gate` | a block that arrives after the robot committed, cutting the retreat | `mode="stop"`, delayed past the arrival |

A one-shot crossing was defeated by a faster robot: A and B cruise above the assumed
speed, arrive early and slide through before the trigger. Every barrier therefore
sweeps a **window** that opens before the fastest plausible arrival, not a single
crossing. That change is why the scene bites at all.

## Result (seed 11, five traps, 28.5 m)

| method | ended | how | traps passed |
| --- | --- | --- | --- |
| A reactive | 9.20 s | static collision | 1 / 5 |
| B predictive | 9.20 s | target collision | 1 / 5 |
| C occlusion-aware | 13.50 s | target collision | 1 / 5 |
| D occlusion + supervisor | 13.50 s | target collision | 1 / 5 |

Nobody gets through. The reactive method does not even dodge the first sweeper: it
drives into the corridor wall trying. The occlusion-aware pair survives 4.3 seconds
longer, which is the whole of its margin here.

Figures: `results/fig_iwanna.png` (corridor, trap positions and firing times, the
four trajectories and where each died) and `results/fig_iwanna_timeline.png` (each
run against the trap firings).

## What this says

This is a stress test, not a benchmark: it is designed to be unbeatable by naive
time-based reasoning, and it currently is unbeatable by the whole stack. The useful
information is in the timeline - how far each controller gets - not in a win rate.
The corridor also makes the limit obvious: a 0.6 m/s robot needs about 0.9 m to
stop, and the corridor gives it 1.6 m, so any barrier appearing within 1.5 m is
already unrecoverable.

## Reproduce

```powershell
.venv\Scripts\python.exe -m experiments.iwanna_demo --traps 5
.venv\Scripts\python.exe -m unittest tests.test_iwanna -v
```

## Limits

* Traps are timed from a nominal arrival; a robot with a very different speed can
  meet them earlier or later. The window mitigates this but does not eliminate it.
* The barrier motions are the simulator's ordinary target modes, so a trap cannot
  react to the robot's actual position. That would need an event hook in the
  simulator, which does not exist.
* One seed. Two other tunings were tried while building it (room grids, wider
  barriers) and both failed to produce a legal barrier at all; the qualitative
  result - the stack does not pass - did not change.
