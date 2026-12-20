import math
import time
import unittest
from dataclasses import replace

import numpy as np

from planner import Config, Mapper, astar, configure, estimate_floor, floor_basis, classify_height, explore_frontiers


class SearchTests(unittest.TestCase):
    def test_route_around_wall(self):
        grid = np.ones((30, 30), np.uint8)
        grid[5:25, 15] = 2
        path, status, _ = astar(grid, (3, 15), (27, 15))
        self.assertEqual(status, "ready")
        self.assertTrue(any(z < 5 or z >= 25 for x, z in path))
        self.assertTrue(all(grid[z, x] == 1 for x, z in path))

    def test_no_diagonal_corner_cut(self):
        grid = np.array([[1, 2], [2, 1]], np.uint8)
        self.assertEqual(astar(grid, (0, 0), (1, 1))[1], "no_path")

    def test_unknown_blocked_unless_explicitly_enabled(self):
        grid = np.ones((3, 5), np.uint8)
        grid[:, 2] = 0
        self.assertEqual(astar(grid, (0, 1), (4, 1))[1], "no_path")
        self.assertEqual(astar(grid, (0, 1), (4, 1), True)[1], "ready")

    def test_occupied_endpoints_and_bounds(self):
        grid = np.ones((5, 5), np.uint8)
        grid[2, 2] = 3
        self.assertEqual(astar(grid, (0, 0), (2, 2))[1], "goal_blocked")
        self.assertEqual(astar(grid, (2, 2), (0, 0))[1], "start_blocked")
        self.assertEqual(astar(grid, (0, 0), (5, 0))[1], "outside_grid")


class FloorTests(unittest.TestCase):
    def test_noisy_distant_floor_does_not_become_obstacles(self):
        distances = np.array([1., 2., 3., 4., 5.])
        heights = np.array([.03, .05, .08, .12, .18])
        ground, obstacle = classify_height(heights, distances, Config())
        self.assertTrue(ground.all())
        self.assertFalse(obstacle.any())
        _, real_obstacle = classify_height(np.array([.12, .20, .35]), np.array([.5, 2., 4.]), Config())
        self.assertTrue(real_obstacle.all())

    def test_tilted_floor_with_obstacles(self):
        rng = np.random.default_rng(5)
        x, z = rng.uniform(-2, 2, 6000), rng.uniform(0.3, 4, 6000)
        y = 0.2*x + 0.08*z + 0.16 + rng.normal(0, 0.004, len(x))
        ground = np.c_[x, y, z]
        clutter = rng.uniform([-2, -1, .3], [2, .4, 4], (2500, 3))
        plane = estimate_floor(np.r_[ground, clutter])
        self.assertIsNotNone(plane)
        n, d, confidence = plane
        self.assertGreater(confidence, .5)
        self.assertLess(np.median(np.abs(ground@n+d)), .007)
        right, forward = floor_basis(n)
        self.assertAlmostEqual(float(right@n), 0, places=6)
        self.assertAlmostEqual(float(forward@n), 0, places=6)
        self.assertGreater(right[0], .9)
        self.assertGreater(forward[2], .9)

    def test_wall_is_not_floor(self):
        rng = np.random.default_rng(8)
        p = np.c_[rng.uniform(-2, 2, 2000), rng.uniform(0, 1.5, 2000), np.ones(2000)]
        self.assertIsNone(estimate_floor(p))


class ExplorationTests(unittest.TestCase):
    def test_selects_frontier_without_a_destination(self):
        grid = np.zeros((50, 50), np.uint8)
        grid[0:32, 10:40] = 1
        path, status, _, frontiers = explore_frontiers(grid, (25, 2))
        self.assertEqual(status, "ready")
        self.assertTrue(frontiers)
        self.assertTrue(all(grid[z, x] == 1 for x, z in path))
        self.assertGreater(math.dist(path[0], path[-1]), 6)

    def test_does_not_select_disconnected_frontiers(self):
        grid = np.zeros((50, 50), np.uint8)
        grid[0:15, 15:35] = 1
        grid[25:45, 5:45] = 1
        path, status, _, frontiers = explore_frontiers(grid, (25, 2))
        self.assertEqual(status, "ready")
        self.assertTrue(all(z < 15 for x, z in path))
        self.assertTrue(all(v["cell"][1] < 15 for v in frontiers))

    def test_no_frontier_in_closed_known_room(self):
        grid = np.full((30, 30), 2, np.uint8)
        grid[5:25, 5:25] = 1
        path, status, _, _ = explore_frontiers(grid, (15, 15))
        self.assertEqual(status, "no_reachable_frontier")
        self.assertFalse(path)

    def test_exploration_stops_when_start_blocked(self):
        grid = np.zeros((30, 30), np.uint8)
        grid[0, 15] = 3
        self.assertEqual(explore_frontiers(grid, (15, 0))[1], "start_blocked")

    def test_short_leg_pause_and_unknown_policy(self):
        mapper = Mapper(replace(Config(), resolution=.1, allow_unknown=True))
        mapper.mode = "explore"
        mapper.grid = np.zeros((80, 80), np.uint8)
        mapper.grid[0:45, 25:55] = 1
        mapper.plane = (np.array([0., -1., 0.]), .3, 1.)
        mapper.updated_mono = time.monotonic()
        mapper.updated_at = time.time()
        mapper.replan()
        self.assertEqual(mapper.plan["status"], "ready")
        self.assertIsNone(mapper.goal)
        self.assertFalse(mapper.plan["uses_unknown"])
        self.assertLessEqual(mapper.plan["length_m"], 1.0)
        self.assertGreater(len(mapper.plan["frontier_path"]), len(mapper.plan["path"]))
        self.assertEqual(mapper.plan["subgoal"], mapper.plan["path"][-1])
        mapper.mode = "paused"
        mapper.replan()
        self.assertEqual(mapper.plan["status"], "paused")
        self.assertFalse(mapper.plan["path"])


class MappingTests(unittest.TestCase):
    @staticmethod
    def scene(obstacle=True):
        xx, zz = np.meshgrid(np.arange(-2, 2, .025), np.arange(.3, 5, .025))
        points = np.c_[xx.ravel(), np.full(xx.size, .3), zz.ravel()]
        if obstacle:
            xx, yy = np.meshgrid(np.arange(-.35, .35, .015), np.arange(-.5, .23, .025))
            block = np.c_[xx.ravel(), yy.ravel(), np.full(xx.size, 2.)]
            points = np.r_[points, block]
        return points

    def mapper(self, **kwargs):
        return Mapper(replace(Config(), resolution=.1, floor_mode="manual", camera_height=.3, **kwargs))

    def test_ground_is_free_block_is_inflated_and_path_avoids_it(self):
        mapper = self.mapper()
        mapper.goal = (.9, 3.5)
        mapper.update(self.scene())
        self.assertGreater(mapper.stats["free_cells"], 300)
        ix, iz = mapper.cell(0, 2)
        self.assertEqual(mapper.grid[iz, ix], 2)
        self.assertEqual(mapper.grid[iz-2, ix], 3)
        self.assertEqual(mapper.plan["status"], "ready")
        self.assertTrue(all(mapper.grid[z, x] not in (2, 3) for x, z in map(lambda p: mapper.cell(*p), mapper.plan["path"])))
        self.assertTrue(any(abs(x) > .5 for x, z in mapper.plan["path"]))

    def test_ignore_below_camera(self):
        def wall(z, y0, y1):
            x, y = np.meshgrid(np.linspace(-.6, .6, 150), np.linspace(y0, y1, 60))
            return np.c_[x.ravel(), y.ravel(), np.full(x.size, z)]
        def status(points):
            m = Mapper(Config(resolution=.05, ignore_below_camera=True))
            m.goal = (0., .3)
            m.update(points)
            return m.plan["status"]
        far = wall(2., -.5, -.05)
        self.assertEqual(status(far), "ready")
        self.assertEqual(status(np.r_[far, wall(.3, .03, .3)]), "ready")
        self.assertNotEqual(status(np.r_[far, wall(.45, -.4, .1)]), "ready")
        self.assertNotEqual(status(wall(2., .05, .3)), "ready")

    def test_floor_only_is_not_obstacle(self):
        mapper = self.mapper()
        mapper.update(self.scene(False))
        self.assertEqual(mapper.stats["obstacle_cells"], 0)

    def test_flat_depth_fragment_stays_unknown_instead_of_filling_floor(self):
        mapper = self.mapper()
        xx, zz = np.meshgrid(np.arange(-.3, .3, .01), np.arange(.8, 1.2, .01))
        fragment = np.c_[xx.ravel(), np.full(xx.size, .15), zz.ravel()]
        mapper.update(np.r_[self.scene(False), fragment])
        self.assertEqual(mapper.stats["obstacle_cells"], 0)
        self.assertGreater(mapper.stats["uncertain_depth_cells"], 5)
        x, z = mapper.cell(0, 1.)
        self.assertEqual(mapper.grid[z, x], 0)

    def test_new_obstacle_changes_active_plan(self):
        mapper = self.mapper()
        mapper.goal = (.9, 3.5)
        mapper.update(self.scene(False))
        before = mapper.plan["path"]
        mapper.update(self.scene(True))
        self.assertEqual(mapper.plan["status"], "ready")
        self.assertNotEqual(before, mapper.plan["path"])

    def test_obstacle_clears_when_new_rays_observe_free_space(self):
        mapper = self.mapper()
        mapper.update(self.scene(True))
        mapper.update(self.scene(False))
        ix, iz = mapper.cell(0, 2)
        self.assertNotEqual(mapper.grid[iz, ix], 2)

    def test_occluded_space_stays_unknown(self):
        mapper = self.mapper()
        mapper.goal = (0, 3.5)
        mapper.update(self.scene())
        self.assertEqual(mapper.plan["status"], "goal_unknown")
        self.assertEqual(mapper.grid[mapper.cell(0, 3.5)[1], mapper.cell(0, 3.5)[0]], 0)

    def test_expired_obstacle_and_stale_plan(self):
        mapper = self.mapper()
        mapper.goal = (0, 3)
        mapper.update(self.scene())
        mapper.seen -= 2
        mapper.update(np.empty((0, 3)))
        self.assertEqual(mapper.stats["obstacle_cells"], 0)
        mapper.updated_mono -= 3
        snap = mapper.snapshot()
        self.assertTrue(snap["stale"])
        self.assertEqual(snap["plan"]["path"], [])
        self.assertEqual(snap["plan"]["status"], "camera_stale")

    def test_no_floor_no_plan(self):
        mapper = Mapper()
        mapper.goal = (0, 2)
        mapper.update(np.empty((0, 3)))
        self.assertEqual(mapper.plan["status"], "waiting_floor")
        self.assertFalse(np.any(mapper.grid))

    def test_coordinates_and_same_cell_goal(self):
        mapper = self.mapper()
        self.assertEqual(mapper.point({"x": 0, "z": 2}), (0, 2))
        for point in ({"x": 4, "z": 2}, {"x": math.nan, "z": 2}, {"x": True, "z": 1}, {}):
            with self.assertRaises(ValueError):
                mapper.point(point)
        mapper.goal = (0.02, 0.04)
        mapper.update(self.scene(False))
        self.assertEqual(mapper.plan["path"][0], mapper.start)
        self.assertEqual(mapper.plan["path"][-1], mapper.goal)

    def test_config_rejects_bad_values(self):
        for data in ({"robot_radius": -1}, {"robot_radius": True}, {"allow_unknown": 1},
                     {"camera_height": math.inf}, {"floor_mode": "other"},
                     {"obstacle_min_height": .5, "obstacle_max_height": .2}):
            with self.assertRaises(ValueError):
                configure(Config(), data)


class FineGridTests(unittest.TestCase):
    def test_default_waits_for_external_goal(self):
        mapper = Mapper(replace(Config(), floor_mode="manual", camera_height=.3))
        mapper.update(MappingTests.scene(False))
        self.assertEqual(mapper.mode, "point")
        self.assertIsNone(mapper.goal)
        self.assertIsNone(mapper.goal_id)
        self.assertEqual(mapper.plan["status"], "waiting_goal")
        self.assertFalse(mapper.plan["path"])
        self.assertEqual(mapper.snapshot()["planning_mode"], "external_goal")

    def test_default_and_live_resolution_change_rebuild_all_arrays(self):
        mapper = Mapper()
        self.assertEqual(mapper.grid.shape, (160, 160))
        mapper.goal = (1., 2.)
        mapper.set_config({"resolution": .1})
        self.assertEqual(mapper.grid.shape, (80, 80))
        self.assertEqual(mapper.seen.shape, (80, 80))
        mapper.set_config({"resolution": .05})
        self.assertEqual(mapper.grid.shape, (160, 160))
        self.assertEqual(len(mapper.snapshot()["grid"]["cells"]), 25600)
        self.assertEqual(mapper.goal, (1., 2.))
        for bad in (.01, 0, True, "0.05", math.nan):
            with self.assertRaises(ValueError):
                mapper.set_config({"resolution": bad})

    def test_close_vertical_obstacles_are_represented_separately(self):
        yy = np.linspace(-.5, .2, 150)
        columns = np.r_[np.c_[np.full(150, .01), yy, np.full(150, 2.)],
                        np.c_[np.full(150, .085), yy, np.full(150, 2.)]]
        mapper = Mapper(replace(Config(), floor_mode="manual", camera_height=.3))
        mapper.update(np.r_[MappingTests.scene(False), columns])
        a, b = mapper.cell(.01, 2.), mapper.cell(.085, 2.)
        self.assertNotEqual(a, b)
        self.assertEqual(mapper.grid[a[1], a[0]], 2)
        self.assertEqual(mapper.grid[b[1], b[0]], 2)
        self.assertEqual(mapper.grid[mapper.cell(.01, 1.75)[1], a[0]], 3)
        self.assertNotEqual(mapper.grid[mapper.cell(.01, 1.55)[1], a[0]], 3)

    def test_exploration_and_short_leg_work_at_both_resolutions(self):
        gains = []
        for resolution in (.1, .05):
            with self.subTest(resolution=resolution):
                mapper = Mapper(replace(Config(), resolution=resolution, allow_unknown=True))
                mapper.mode = "explore"
                x0, z0 = mapper.cell(-1.5, 0)
                x1, z1 = mapper.cell(1.5, 3.2)
                mapper.grid[z0:z1, x0:x1] = 1
                mapper.plane = (np.array([0., -1., 0.]), .3, 1.)
                mapper.updated_mono = time.monotonic()
                mapper.replan()
                self.assertEqual(mapper.plan["status"], "ready")
                self.assertFalse(mapper.plan["uses_unknown"])
                self.assertLessEqual(mapper.plan["length_m"], 1.)
                gains.append(mapper.frontiers[0]["gain_m2"])
                for point in mapper.plan["frontier_path"]:
                    x, z = mapper.cell(*point)
                    self.assertEqual(mapper.grid[z, x], 1)
        self.assertLess(abs(gains[0]-gains[1]), .3)


if __name__ == "__main__":
    unittest.main()
