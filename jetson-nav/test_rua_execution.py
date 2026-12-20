import asyncio
import unittest

from rua_execution import GuardedExecution, ReplanRequired


class FakePlanner(GuardedExecution):
    def __init__(self, fail=False, blocked=False, blocked_at_start=False):
        self.calls, self.fail, self.blocked = [], fail, blocked
        self.blocked_at_start = blocked_at_start

    async def request(self, path, data=None):
        self.calls.append(path)
        if path == "/api/plan":
            return {"goal_id": "goal", "status": "ready", "sequence": 10, "config_version": 1}
        if path == "/api/execution/update" and self.fail:
            raise OSError("planner unavailable")
        stopped = (self.blocked and path == "/api/execution/update") or (self.blocked_at_start and path == "/api/execution")
        return {"execution": {"execution_id": "run", "state": "stopped" if stopped else "active",
                              "stop_required": stopped, "reason": "trajectory_blocked" if stopped else None}}


class RuaExecutionTests(unittest.IsolatedAsyncioTestCase):
    async def test_obstacle_at_arming_cancels_and_acknowledges_without_starting_motion(self):
        planner = FakePlanner(blocked_at_start=True)
        stopped = []
        async def motion():
            self.fail("Motion must not start for a blocked committed path")
        async def stop():
            stopped.append(True)
        with self.assertRaises(ReplanRequired):
            await planner.run(goal_id="goal", motion=motion, stop=stop,
                              remaining_path=lambda: [[0, .05], [0, .5]])
        self.assertEqual(stopped, [True])
        self.assertIn("/api/execution/stopped", planner.calls)

    async def test_obstacle_cancels_producer_calls_rua_cancel_and_returns_to_agent(self):
        for blocked in (True, False):
            with self.subTest(obstacle=blocked):
                planner = FakePlanner(blocked=blocked, fail=not blocked)
                stopped, canceled = [], []
                async def motion():
                    try:
                        await asyncio.sleep(10)
                    finally:
                        canceled.append(True)
                async def stop():
                    stopped.append("job.cancel")
                with self.assertRaises(ReplanRequired):
                    await planner.run(goal_id="goal", motion=motion, stop=stop,
                                      remaining_path=lambda: [[0, .05], [0, .5]])
                self.assertEqual(stopped, ["job.cancel"])
                self.assertEqual(canceled, [True])
                self.assertEqual(planner.calls.count("/api/execution"), 1)
                self.assertIn("/api/execution/stopped", planner.calls)

    async def test_normal_finish_does_not_cancel_rua_job(self):
        planner = FakePlanner()
        async def motion():
            return "completed"
        async def stop():
            self.fail("A normal completion must not invoke cancel")
        result = await planner.run(goal_id="goal", motion=motion, stop=stop,
                                   remaining_path=lambda: [[0, .05], [0, .5]])
        self.assertEqual(result, "completed")
        self.assertIn("/api/execution/finish", planner.calls)

    async def test_failed_rua_stop_is_not_acknowledged_as_success(self):
        planner = FakePlanner(blocked=True)
        async def motion():
            await asyncio.sleep(10)
        async def stop():
            raise OSError("RUA disconnected")
        with self.assertRaises(ReplanRequired) as caught:
            await planner.run(goal_id="goal", motion=motion, stop=stop,
                              remaining_path=lambda: [[0, .05], [0, .5]])
        self.assertIn("RUA disconnected", caught.exception.stop_error)
        self.assertNotIn("/api/execution/stopped", planner.calls)


if __name__ == "__main__":
    unittest.main()
