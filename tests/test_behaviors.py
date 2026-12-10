"""Tests for the behaviour vocabulary and the moving objects."""
from __future__ import annotations

import unittest

from simulation.behaviors import (
    BEHAVIOR_SPECS, BEHAVIORS, build_movers, build_npcs, build_population,
)
from simulation.floorplan import generate_floorplan

SIMULATOR_MODES = {"loop", "pingpong", "stop"}


class TestBehaviorVocabulary(unittest.TestCase):
    def test_every_class_is_a_mode_of_the_simulator(self):
        for behavior in BEHAVIORS:
            spec = BEHAVIOR_SPECS[behavior]
            self.assertIn(spec["mode"], SIMULATOR_MODES,
                          f"{behavior} is not one of the simulator's modes")

    def test_classes_are_distinguishable_by_their_parameters(self):
        """Two classes may share a mode, but not the whole parameter set."""
        seen = {}
        for behavior, spec in BEHAVIOR_SPECS.items():
            key = (spec["mode"], float(spec["pause"]), bool(spec["accel"]))
            self.assertNotIn(key, seen, f"{behavior} duplicates {seen.get(key)}")
            seen[key] = behavior

    def test_population_has_people_and_objects(self):
        plan = generate_floorplan(0)
        specs = build_population(plan, 0, npcs=3, movers=1)
        kinds = [spec["kind"] for spec in specs]
        self.assertEqual(kinds.count("npc"), 3)
        self.assertEqual(kinds.count("object"), 1)
        for spec in specs:
            self.assertEqual(spec["behavior"] in BEHAVIORS
                             or spec["behavior"] == "object_shuttle", True)

    def test_movers_are_slower_and_fatter_than_people(self):
        plan = generate_floorplan(1)
        movers = build_movers(plan, 1, count=2)
        npcs = build_npcs(plan, 1, count=2)
        self.assertTrue(all(m["radius"] > n["radius"] for m in movers for n in npcs))
        self.assertTrue(all(m["speed"] < 0.35 for m in movers))

    def test_mover_shuttles_stay_inside_the_map(self):
        for seed in range(6):
            plan = generate_floorplan(seed)
            for spec in build_movers(plan, seed, count=2):
                for x, y in spec["waypoints"]:
                    self.assertGreater(x, 0.3)
                    self.assertLess(x, plan.width - 0.3)
                    self.assertGreater(y, 0.3)
                    self.assertLess(y, plan.height - 0.3)

    def test_behaviors_reproduce_with_the_documented_arguments(self):
        """A class is only a name for arguments a reader can type by hand."""
        spec = BEHAVIOR_SPECS["loop_pausing"]
        self.assertEqual(spec["mode"], "loop")
        self.assertGreater(spec["pause"], 0.0)
        spec = BEHAVIOR_SPECS["stop_once"]
        self.assertEqual(spec["mode"], "stop")
        self.assertIsNotNone(spec["accel"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
