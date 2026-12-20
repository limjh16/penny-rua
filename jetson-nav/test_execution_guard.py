import time
import unittest
from dataclasses import replace

import numpy as np

from execution_guard import ExecutionGuard, GuardConflict
from planner import Config, Mapper


class ExecutionGuardTests(unittest.TestCase):
    def setUp(self):
        self.mapper = Mapper(replace(Config(), resolution=.1))
        self.mapper.grid[:] = 1
        self.mapper.plane = (np.array([0., -1., 0.]), .3, 1.)
        self.mapper.updated_mono = time.monotonic()
        self.mapper.updated_at = time.time()
        self.mapper.frame = 1
        self.mapper.goal = (0., 1.)
        self.mapper.goal_id = "rua-test"
        self.mapper.replan()
        self.guard = ExecutionGuard()

    def start(self, path=None):
        return self.guard.start(self.mapper, {
            "goal_id": "rua-test", "sequence": self.mapper.frame,
            "config_version": self.mapper.config_version,
            "remaining_path": path or [[0., .05], [0., 1.]],
        })

    def test_old_trajectory_stops_even_if_replanner_finds_detour(self):
        self.start()
        x, z = self.mapper.cell(0, .55)
        self.mapper.grid[z, x] = 3
        self.mapper.replan()
        self.assertEqual(self.mapper.plan["status"], "ready")
        self.assertTrue(any(abs(x) > .01 for x, z in self.mapper.plan["path"]))
        status = self.guard.snapshot(self.mapper)
        self.assertTrue(status["stop_required"])
        self.assertEqual(status["reason"], "trajectory_blocked")
        self.assertFalse(status["executor_stop_acknowledged"])

    def test_clearing_obstacle_or_refresh_does_not_resume(self):
        old = self.start()
        x, z = self.mapper.cell(0, .55)
        self.mapper.grid[z, x] = 2
        self.guard.evaluate(self.mapper)
        self.mapper.grid[z, x] = 1
        status = self.guard.refresh(self.mapper, {"execution_id": old["execution_id"],
                                                 "remaining_path": [[0, .05], [0, .8]]})
        self.assertEqual(status["state"], "stopped")
        with self.assertRaises(GuardConflict):
            self.start()
        self.guard.acknowledge(self.mapper, {"execution_id": old["execution_id"]})
        new = self.start()
        self.assertEqual(new["state"], "active")
        self.assertNotEqual(old["execution_id"], new["execution_id"])

    def test_unknown_space_is_not_executable_even_in_preview_mode(self):
        self.mapper.config = replace(self.mapper.config, allow_unknown=True)
        x, z = self.mapper.cell(0, .55)
        self.mapper.grid[z, x] = 0
        status = self.start()
        self.assertEqual(status["reason"], "trajectory_unknown")

    def test_diagonal_corner_obstacle_is_checked(self):
        x, z = self.mapper.cell(.15, .05)
        self.mapper.grid[z, x] = 2
        reason, _ = self.guard.path_problem(self.mapper, [[.05, .05], [.15, .15]])
        self.assertEqual(reason, "trajectory_blocked")

    def test_straight_path_on_cell_boundary_checks_both_sides(self):
        x, z = self.mapper.cell(-.05, .55)
        self.mapper.grid[z, x] = 3
        reason, _ = self.guard.path_problem(self.mapper, [[0., .05], [0., 1.]])
        self.assertEqual(reason, "trajectory_blocked")

    def test_missing_heartbeat_or_camera_stops(self):
        self.start()
        self.guard.current["updated_mono"] -= 1
        self.assertEqual(self.guard.snapshot(self.mapper)["reason"], "execution_update_stale")
        self.guard.acknowledge(self.mapper, {"execution_id": self.guard.current["execution_id"]})
        self.start()
        self.mapper.updated_mono -= 2
        self.assertEqual(self.guard.snapshot(self.mapper)["reason"], "camera_stale")

    def test_goal_config_or_floor_changes_stop(self):
        for change, reason in (("goal", "goal_changed"), ("config", "configuration_changed"),
                               ("floor", "floor_unavailable")):
            with self.subTest(change=change):
                self.setUp()
                self.start()
                if change == "goal":
                    self.mapper.goal_id = "other"
                elif change == "config":
                    self.mapper.config_version += 1
                else:
                    self.mapper.plane = None
                self.assertEqual(self.guard.snapshot(self.mapper)["reason"], reason)

    def test_active_execution_cannot_be_replaced_silently(self):
        self.start()
        with self.assertRaises(GuardConflict):
            self.start()
        with self.assertRaises(GuardConflict):
            self.guard.refresh(self.mapper, {"execution_id": "wrong", "remaining_path": [[0, .05], [0, 1.]]})

    def test_finish_and_stop_acknowledgement(self):
        status = self.start()
        body = {"execution_id": status["execution_id"]}
        self.guard.stop(self.mapper)
        status = self.guard.acknowledge(self.mapper, body)
        self.assertTrue(status["stop_required"])
        self.assertTrue(status["executor_stop_acknowledged"])
        self.start()
        status = self.guard.finish(self.mapper, {"execution_id": self.guard.current["execution_id"]})
        self.assertEqual(status["state"], "finished")
        self.assertFalse(status["stop_required"])


if __name__ == "__main__":
    unittest.main()
