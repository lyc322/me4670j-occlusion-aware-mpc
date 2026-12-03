import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
from robot import DT, START, GOAL, step, docked, angle_error
from mpc import MPC

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--save-only', action='store_true')
    parser.add_argument('--max-steps', type=int, default=300)
    args = parser.parse_args()
    mpc = MPC()
    state = START.copy()
    prev = np.zeros(2)
    states, controls, times = [state.copy()], [], []
    success = False
    for k in range(args.max_steps):
        t = time.perf_counter()
        try:
            u, pred = mpc.solve(state, GOAL, prev)
        except RuntimeError as exc:
            print('Solver failed; ending this empty-world test:', exc)
            break
        times.append(time.perf_counter()-t)
        state = step(state, u)
        states.append(state.copy())
        controls.append(u.copy())
        prev = u
        if docked(state, u):
            success = True
            break
    states = np.array(states)
    controls = np.array(controls).reshape(-1,2)
    np.savez('phase1_log.npz', states=states, controls=controls, solve_seconds=times, dt=DT, goal=GOAL, success=success)
    print(f'Docked: {success}; simulated time: {len(controls)*DT:.1f}s')
    print(f'Final position error: {np.linalg.norm(state[:2]-GOAL[:2]):.4f} m')
    print(f'Final heading error: {abs(np.rad2deg(angle_error(state[2],GOAL[2]))):.2f} deg')
    if times: print(f'Mean solve time: {np.mean(times)*1000:.1f} ms; p95: {np.percentile(times,95)*1000:.1f} ms')
    fig, ax = plt.subplots(figsize=(7,5))
    ax.plot(states[:,0],states[:,1],label='Executed path')
    ax.scatter(*START[:2], label='Start')
    ax.scatter(*GOAL[:2], marker='*', s=160,label='Dock target')
    ax.quiver([START[0],state[0],GOAL[0]], [START[1],state[1],GOAL[1]], np.cos([START[2],state[2],GOAL[2]]), np.sin([START[2],state[2],GOAL[2]]), angles='xy',scale_units='xy',scale=4)
    ax.set(xlabel='x (m)',ylabel='y (m)',title=f'Phase 1: empty-world pose regulation (success={success})')
    ax.axis('equal'); ax.grid(True); ax.legend(); fig.tight_layout()
    fig.savefig('phase1_path.png', dpi=150)
    if not args.save_only: plt.show()
    return 0 if success else 1

if __name__ == '__main__':
    raise SystemExit(main())
