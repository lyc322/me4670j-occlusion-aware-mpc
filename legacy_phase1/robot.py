import numpy as np

DT = 0.1
V_MAX = 0.6
W_MAX = 1.5
START = np.array([0.5, 0.5, 0.2])
GOAL = np.array([3.0, 2.0, 0.0])

def step(state, control, dt=DT):
    x, y, theta = state
    v, w = control
    return np.array([x + dt*v*np.cos(theta), y + dt*v*np.sin(theta), theta + dt*w])

def angle_error(a, b):
    return np.arctan2(np.sin(a-b), np.cos(a-b))

def docked(state, control, goal=GOAL):
    return (np.linalg.norm(state[:2]-goal[:2]) < 0.05
            and abs(angle_error(state[2], goal[2])) < np.deg2rad(5)
            and abs(control[0]) < 0.05 and abs(control[1]) < 0.1)
