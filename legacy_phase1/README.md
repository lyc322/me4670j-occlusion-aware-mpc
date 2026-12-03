# ME4670J — Phase 1 starter

Empty, planar simulation only. No obstacles, LiDAR, physical dock, localization noise, collision checks, acceleration hard constraints, or Webots yet. Uses perfect robot pose for unit testing. This is not a safe real-robot controller or completed proposal.

Python 3.11 recommended. Run `python -m pip install -r requirements.txt` and `python main.py` from this directory. Use `python main.py --save-only` without a display. Outputs `phase1_log.npz` and `phase1_path.png` in the working directory.

- `robot.py`: unicycle kinematics, initial/goal pose, docking tolerance.
- `mpc.py`: CasADi/IPOPT nonlinear MPC, repeated solve and shifted warm start; input limits and soft change penalty.
- `main.py`: closed-loop test, timing, plot.

Experiments: change START, GOAL, N, and cost weights separately; log position/heading error and solver latency. Bounds and tolerances are illustrative. An infeasible/failed solver terminates this empty-world demonstration; it is not a safety fallback for moving obstacles.
