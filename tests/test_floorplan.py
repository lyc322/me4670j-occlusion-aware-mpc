"""Unit tests for the procedural floor plan and the NPC grammar.

Written as ``unittest`` cases so the CI job (``python -m unittest discover -s
tests``) collects them; no optional dependency is needed here.
"""
from __future__ import annotations

import unittest

import numpy as np

from simulation.floorplan import (
    ARCHETYPES, build_npcs, floorplan_dataset, generate_floorplan, place_furniture,
)


class TestFloorPlan(unittest.TestCase):
    def setUp(self):
        self.plan = generate_floorplan(0, cols=4, rows=3)

    def test_room_count_and_doorways(self):
        plan = self.plan
        self.assertEqual(len(plan.cell_rects), plan.cols * plan.rows)
        # a spanning tree over 12 rooms needs 11 doorways, plus the extra loops
        self.assertGreaterEqual(len(plan.doors), plan.cols * plan.rows - 1)

    def test_every_room_is_reachable_through_doorways(self):
        plan = self.plan
        seen = {plan.start_room}
        stack = [plan.start_room]
        while stack:
            room = stack.pop()
            for nxt, _door in plan.neighbours(room):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        self.assertEqual(len(seen), plan.cols * plan.rows)

    def test_deterministic_per_seed(self):
        again = generate_floorplan(0, cols=4, rows=3)
        self.assertEqual(again.walls, self.plan.walls)
        self.assertEqual(len(again.doors), len(self.plan.doors))
        self.assertEqual(again.start, self.plan.start)
        self.assertEqual(again.dock, self.plan.dock)

    def test_start_and_dock_are_in_different_free_rooms(self):
        plan = self.plan
        self.assertNotEqual(plan.start_room, plan.dock_room)
        for pose in (plan.start, plan.dock):
            room = plan.room_of(pose[:2])
            xmin, ymin, xmax, ymax = plan.cell_rects[room[0] * plan.cols + room[1]]
            self.assertTrue(xmin < pose[0] < xmax and ymin < pose[1] < ymax)

    def test_npc_waypoints_are_inside_the_map_and_clear_of_walls(self):
        for seed in (0, 1, 2):
            plan, specs, scenario = floorplan_dataset([seed], npcs=3)[0]
            self.assertEqual(len(specs), 3)
            problems = scenario.validate()
            self.assertEqual(problems, [], f"seed {seed}: {problems[:2]}")
            for spec in specs:
                self.assertIn(spec["archetype"], ARCHETYPES)
                self.assertGreaterEqual(len(spec["waypoints"]), 2)

    def test_furniture_never_sits_on_a_routine(self):
        plan = generate_floorplan(5, cols=4, rows=3)
        specs = build_npcs(plan, 5, count=3)
        routes = [np.asarray(spec["waypoints"], dtype=float) for spec in specs]
        place_furniture(plan, routes, seed=5)
        for box in plan.furniture:
            for route in routes:
                for a, b in zip(route[:-1], route[1:]):
                    for t in np.linspace(0.0, 1.0, 20):
                        x, y = a + t * (b - a)
                        dx = max(box[0] - x, 0.0, x - box[2])
                        dy = max(box[1] - y, 0.0, y - box[3])
                        self.assertGreater(np.hypot(dx, dy), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
