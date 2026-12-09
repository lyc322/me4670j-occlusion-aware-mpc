"""Tests for the polyomino house generator."""
from __future__ import annotations

import unittest

import numpy as np

from simulation.behaviors import build_population
from simulation.floorplan import MAX_ROOM_BLOCKS, generate_floorplan, place_furniture


class TestPolyominoHouse(unittest.TestCase):
    def setUp(self):
        self.plan = generate_floorplan(0)

    def test_rooms_tile_the_map_without_overlap(self):
        plan = self.plan
        covered = {}
        for room in plan.rooms:
            for block in room.blocks:
                self.assertNotIn(block, covered, "a block belongs to two rooms")
                covered[block] = room.index
        expected = {(bx, by) for by in range(plan.rows) for bx in range(plan.cols)}
        self.assertEqual(set(covered), expected)

    def test_room_sizes_are_varied_but_bounded(self):
        for seed in range(6):
            plan = generate_floorplan(seed)
            sizes = {len(room.blocks) for room in plan.rooms}
            self.assertGreaterEqual(min(sizes), 1)
            self.assertLessEqual(max(sizes), MAX_ROOM_BLOCKS)
            self.assertGreater(len(sizes), 1, f"seed {seed} has only one room size")

    def test_all_three_shape_families_appear_across_seeds(self):
        shapes = set()
        for seed in range(10):
            shapes.update(room.shape for room in generate_floorplan(seed).rooms)
        self.assertIn("square", shapes)
        self.assertIn("domino", shapes)
        self.assertIn("L", shapes)

    def test_every_room_is_reachable_through_doorways(self):
        plan = self.plan
        seen = {plan.rooms[0].index}
        stack = list(seen)
        while stack:
            room = stack.pop()
            for nxt, _door in plan.neighbours(room):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        self.assertEqual(len(seen), len(plan.rooms))

    def test_deterministic_per_seed(self):
        again = generate_floorplan(0)
        self.assertEqual([r.blocks for r in again.rooms],
                         [r.blocks for r in self.plan.rooms])
        self.assertEqual(len(again.doors), len(self.plan.doors))
        self.assertEqual(again.start, self.plan.start)
        self.assertEqual(again.dock, self.plan.dock)

    def test_generated_population_is_valid(self):
        for seed in range(8):
            plan = generate_floorplan(seed)
            specs = build_population(plan, seed, npcs=3, movers=1)
            scenario = plan.scenario(f"house_{seed}", npcs=specs)
            self.assertEqual(scenario.validate(), [], f"seed {seed}")

    def test_furniture_never_sits_on_a_routine(self):
        plan = generate_floorplan(5)
        specs = build_population(plan, 5, npcs=3, movers=1)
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

    def test_route_waypoints_stay_clear_of_walls(self):
        plan = self.plan
        specs = build_population(plan, 0, npcs=3, movers=1)
        for spec in specs:
            points = np.asarray(spec["waypoints"], dtype=float)
            for a, b in zip(points[:-1], points[1:]):
                steps = max(2, int(np.ceil(np.linalg.norm(b - a) / 0.05)))
                for i in range(steps + 1):
                    point = a + (b - a) * (i / steps)
                    for xmin, ymin, xmax, ymax in plan.walls:
                        dx = max(xmin - point[0], 0.0, point[0] - xmax)
                        dy = max(ymin - point[1], 0.0, point[1] - ymax)
                        self.assertGreater(np.hypot(dx, dy), 0.2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
