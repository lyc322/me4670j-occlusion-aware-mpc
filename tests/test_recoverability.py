import unittest

import numpy as np

from configs import configs
from planning.recoverability import JunctionRecoveryFilter
from simulation.lidar import Lidar
from simulation.robot import Robot
from simulation.world import Circle, World


class TestJunctionRecovery(unittest.TestCase):
    def setUp(self):
        settings = configs()
        self.robot = Robot(settings["robot"])
        self.world = World({"width": 15, "height": 8, "dock": [14, 4, 0]})
        self.lidar = Lidar(settings["perception"]["lidar"], self.world)
        self.gate = JunctionRecoveryFilter(self.robot, self.world, 10, 4, [8.5, 3.0])

    def test_visible_door_can_be_cleared_but_nearer_return_preserves_unknown(self):
        state = np.array([10.6, 4.0, 0.0])
        self.assertIsNone(self.gate.hidden_front(state, self.lidar.scan(state)))
        scan = self.lidar.scan(state, [Circle(10.0, 3.4, 0.25)])
        self.assertIsNotNone(self.gate.hidden_front(state, scan))

    def test_delayed_braking_adds_to_distance(self):
        state = np.array([6.0, 4.0, 0.0])
        previous = np.array([0.6, 0.0])
        immediate, brake, stopped = self.gate.rollout(state, previous, previous)
        delayed, _, delayed_stopped = self.gate.rollout(state, previous, previous, delay=4)
        self.assertTrue(stopped and delayed_stopped)
        self.assertAlmostEqual(brake[0], 0.55)
        self.assertAlmostEqual(delayed[-1, 0] - immediate[-1, 0], 0.24)

    def test_hidden_occupancy_can_reach_lane_over_time(self):
        state = np.array([9.6, 4.0, 0.0])
        self.assertGreater(self.gate.clearance(np.tile(state, (2, 1)), [], 3.0), 0)
        self.assertLess(self.gate.clearance(np.tile(state, (14, 1)), [], 3.0), 0)

    def test_history_repopulates_cleared_branch_from_both_ends_on_missing_scans(self):
        gate = JunctionRecoveryFilter(self.robot, self.world, 10, 4, [8.5, 3.0],
                                      use_history=True)
        state = np.array([10.6, 4.0, 0.0])
        self.assertIsNone(gate.hidden_front(state, self.lidar.scan(state)))
        gate.hidden_front(state, None)
        first = np.count_nonzero(gate.possible_centers)
        self.assertTrue(gate.possible_centers[0] and gate.possible_centers[-1])
        gate.hidden_front(state, None)
        self.assertLess(first, np.count_nonzero(gate.possible_centers))
        self.assertLess(np.count_nonzero(gate.possible_centers), len(gate.branch_y))

    def test_midstep_wall_intersection_is_rejected(self):
        wall_world = World({"width": 15, "height": 8, "dock": [14, 4, 0],
                            "walls": [[9.98, 3.5, 10.02, 4.5]]})
        gate = JunctionRecoveryFilter(self.robot, wall_world, 11, 4, [8.5, 3.0])
        path = np.array([[9.8, 4, 0], [10.2, 4, 0]])
        self.assertLess(gate.clearance(path, [], None), 0)
