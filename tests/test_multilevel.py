"""Tests for multi-level houses: stacking, the lift, and level isolation."""
from __future__ import annotations

import unittest

import numpy as np

from simulation.energy import DriveModel
from simulation.multilevel import FLOOR_HEIGHT, generate_multilevel_house


class TestMultiLevelHouse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.house = generate_multilevel_house(7, floors=2)

    def test_floors_are_stacked_with_heights(self):
        self.assertEqual(len(self.house.levels), 2)
        self.assertAlmostEqual(self.house.levels[0].height, 0.0)
        self.assertAlmostEqual(self.house.levels[1].height, FLOOR_HEIGHT)

    def test_every_floor_has_its_own_obstacles_and_dock(self):
        for level in self.house.levels:
            self.assertGreater(len(level.walls), 0)
            self.assertNotEqual(tuple(level.start), tuple(level.dock))
            self.assertEqual(level.map_overrides()["walls"], level.walls)

    def test_lift_is_on_both_floors_at_the_same_place(self):
        # the shaft must line up: same plan coordinates on every level
        for level in self.house.levels:
            self.assertTrue(np.allclose(level.lift_xy, self.house.lift.xy))

    def test_level_maps_are_independent(self):
        """A point free on one floor need not be free on the other."""
        from simulation.world import World

        worlds = [World(level.map_overrides(), 0.17, 0.25) for level in self.house.levels]
        disagreements = 0
        for x in np.linspace(0.5, 9.5, 30):
            for y in np.linspace(0.5, 7.5, 24):
                a = worlds[0].is_free((x, y), 0.01)
                b = worlds[1].is_free((x, y), 0.01)
                disagreements += int(a != b)
        self.assertGreater(disagreements, 0)

    def test_lift_energy_is_charged(self):
        drive = DriveModel()
        mission = self.house.mission_energy_wh(drive, [0.01, 0.01])
        self.assertAlmostEqual(mission["lift_wh"], 0.0743, places=3)
        self.assertAlmostEqual(mission["total_wh"], 0.01 + 0.01 + mission["lift_wh"], places=6)

    def test_generation_is_deterministic(self):
        again = generate_multilevel_house(7, floors=2)
        for a, b in zip(self.house.levels, again.levels):
            self.assertEqual(a.walls, b.walls)
            self.assertEqual(a.furniture, b.furniture)
            self.assertEqual(a.start, b.start)


if __name__ == "__main__":
    unittest.main(verbosity=2)
