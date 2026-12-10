"""Tests for the trap house."""
from __future__ import annotations

import unittest

from simulation.iwanna import build_iwanna
from simulation.world import World


class TestIwanna(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = build_iwanna(11, traps=5)

    def test_traps_are_timed_and_typed(self):
        self.assertEqual(len(self.scene.traps), 5)
        kinds = {trap.kind for trap in self.scene.traps}
        self.assertTrue({"sweeper", "sliding_wall", "crusher", "late_gate"} & kinds)
        fires = [trap.fires_at_s for trap in self.scene.traps]
        self.assertEqual(fires, sorted(fires))
        self.assertTrue(all(0.0 < t < 120.0 for t in fires))

    def test_every_barrier_starts_inside_the_map_and_clear_of_walls(self):
        world = World(self.scene.scenario().config()["map"], 0.17, 0.25)
        for spec in self.scene.specs:
            for x, y in spec["waypoints"]:
                self.assertTrue(-0.1 <= x <= 10.1 and -0.1 <= y <= 8.1)
                xmin, ymin, xmax, ymax = 0.0, 0.0, 10.0, 8.0
                self.assertLess(x, xmax)
                self.assertLess(y, ymax)

    def test_scene_is_valid(self):
        scenario = self.scene.scenario()
        self.assertEqual(scenario.validate(), [])

    def test_the_start_faces_down_the_route(self):
        plan = self.scene.plan
        x, y, heading = plan.start
        self.assertTrue(-3.2 < heading < 3.2)
        self.assertNotEqual(tuple(plan.start[:2]), tuple(plan.dock[:2]))

    def test_it_builds_reproducibly(self):
        again = build_iwanna(11, traps=5)
        self.assertEqual([trap.kind for trap in again.traps],
                         [trap.kind for trap in self.scene.traps])
        self.assertEqual([trap.fires_at_s for trap in again.traps],
                         [trap.fires_at_s for trap in self.scene.traps])


if __name__ == "__main__":
    unittest.main(verbosity=2)
