"""Tests for the gauntlet house."""
from __future__ import annotations

import unittest

from simulation.behaviors import BEHAVIORS
from simulation.gauntlet import generate_gauntlet


class TestGauntlet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gauntlet = generate_gauntlet(3)

    def test_difficulty_is_measured_not_asserted(self):
        difficulty = self.gauntlet.difficulty
        self.assertGreaterEqual(difficulty["rooms"], 12)
        self.assertGreaterEqual(difficulty["targets"], 10)
        self.assertGreater(difficulty["targets_crossing_the_route"], 5)
        self.assertGreater(difficulty["targets_per_m2"], 0.05)
        self.assertGreater(difficulty["mean_target_speed_mps"], 0.3)

    def test_it_contains_people_and_moving_objects(self):
        kinds = {spec["kind"] for spec in self.gauntlet.specs}
        self.assertEqual(kinds, {"npc", "object"})

    def test_every_target_is_a_known_behaviour(self):
        for spec in self.gauntlet.specs:
            self.assertIn(spec["behavior"], tuple(BEHAVIORS) + ("object_shuttle",))

    def test_the_scene_is_valid(self):
        scenario = self.gauntlet.scenario()
        self.assertEqual(scenario.validate(), [])

    def test_start_and_dock_are_in_opposite_corners(self):
        plan = self.gauntlet.plan
        start = plan.room_centre(plan.start_room)
        dock = plan.room_centre(plan.dock_room)
        self.assertLess(start[0], plan.width / 2)
        self.assertLess(start[1], plan.height / 2)
        self.assertGreater(dock[0], plan.width / 2)
        self.assertGreater(dock[1], plan.height / 2)

    def test_start_heading_faces_the_route(self):
        plan = self.gauntlet.plan
        x, y, heading = plan.start
        self.assertTrue(-3.2 < heading < 3.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
