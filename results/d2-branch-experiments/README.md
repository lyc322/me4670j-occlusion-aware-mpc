# Visibility-aware branch MPC experiments

The controller uses LiDAR history to update possible pedestrian occupancy. It evaluates a shared motion prefix with two continuations and passes the selected speed and reference to Final's nonlinear MPC. Start with the [52-second demo](final-d2-demo.mp4), [comparison figure](final-d2-comparison.png), or [implementation and reproduction guide](../../experiments/BRANCH_D2.md).

## Paired results

The main matrix covers 60 held-out scenes across doors, pillars, and T-junctions. Each scene ran with all six methods, using the same geometry, pedestrian motion, and LiDAR noise seed.

| Method | Safe docks | Contacts | Timeouts without contact |
| --- | ---: | ---: | ---: |
| B | 51/60 | 9 | 0 |
| D1 | 36/60 | 24 | 0 |
| F | 42/60 | 18 | 0 |
| Fixed approach speed | 49/60 | 11 | 0 |
| Single-trajectory reachability | 19/60 | 5 | 36 |
| Branch MPC | 33/60 | 9 | 18 |

The branch implementation completed 21 scenes in which the single-trajectory controller timed out. It also had four more contacts overall. In the 11 scenes where both docked safely, the median paired docking time was 1.5 seconds longer with branching. The four procedural layouts produced contacts with both the Kalman and learned NPC prediction variants of the branch controller.

[Summary and paired statistics](final-d2-summary.json) · [Main runs](final-d2-matrix.jsonl) · [Memory ablation](final-d2-ablation.jsonl) · [Generated layouts](final-d2-generated.jsonl) · [NPC adapter runs](final-d2-npc.jsonl) · [Prior-map regressions](final-d2-regression.jsonl) · [Hospital-case replay](final-d2-hospital-replay.jsonl)
