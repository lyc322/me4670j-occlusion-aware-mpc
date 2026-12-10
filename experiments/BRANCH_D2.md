# Visibility-aware sampled branch MPC

This experiment is based on Final commit `44bc460`. Method F is included because Final already implements reach-based speed envelopes and probing.

## Controller

The global planner provides an arc-length reference. A 0.16 m free-space grid retains possible hidden pedestrian centers between scans. Nearby evidence comes from actual LiDAR first returns. Walkable-cell dilation propagates uncertainty across frames and predicts possible occupancy at nine times separated by 0.25 s. The local window and pedestrian speed bound are simulation assumptions.

The outer planner enumerates up to four common speed commands. It rolls out each for the first three prediction steps with acceleration limits. After that shared prefix, the nominal branch continues toward the dock while a contingency brakes or reverses along the same reference. The nominal branch models the information available after an expected clear observation. An observed conflict triggers the yield decision, using the current tracker state. The original nonlinear MPC receives a reference and speed envelope from this receding-horizon planner, at its original control rate.

Predicted occupancy is penalized with soft costs. The output records modeled backup clearance shortfalls to characterize infeasible or risky cases. Robot and pedestrian footprint contact is measured from simulation, with the final collision status included in the metric. Timings in the batch were collected under parallel load.

## Experiments

The held-out matrix contains six methods at 60 identical geometry and seed combinations. Doors, pillars and T-junctions each use four geometries and five seeds. The memory ablation uses the same 60 scenes. Two prior maps are replayed with six methods. The four 2 by 2 generated layouts use the team's generator and its dynamic NPCs, with a 1.4 m doorway for valid pedestrian routes.

The optional learned-prediction comparison trains the team's regressor on its existing training scenes. At deployment the adapter uses actual tracked positions, velocities and past estimates to construct features. It blends the learned 2 s displacement with constant velocity, using only current and historical observations. The generated evaluation seeds are separate from training.

## Reproduce locally

```sh
python -m pip install -r requirements.txt imageio-ffmpeg
python -m experiments.branch_d2_study --study matrix --out output/final-d2-matrix.jsonl
python -m experiments.branch_d2_study --study ablation --out output/final-d2-ablation.jsonl
python -m experiments.branch_d2_study --study regression --out output/final-d2-regression.jsonl
python -m experiments.branch_d2_study --study generated --out output/final-d2-generated.jsonl
python -m experiments.branch_d2_npc_study --out output/final-d2-npc.jsonl
python -m experiments.branch_d2_report --out output
```
