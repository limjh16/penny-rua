import argparse
import asyncio
import contextlib
import io
import sys
import types
import unittest
from contextlib import asynccontextmanager
from unittest import mock

sys.path[:0] = ["/home/bb/penny-rua", "/home/bb/jetson-nav"]
import hebbian_rua
import stream_push
import forward_pipeline as F
from hebbian_rua.client.contract.server_api import ArmMode
from rua_execution import ReplanRequired


class AutoContinueTests(unittest.TestCase):
    def run_case(self, reasons, policy="wait", clears=(False, True), goal_changes=False, fault=None, lateral=None):
        calls, clear, goal = [], iter(clears), {}
        arm_state = types.SimpleNamespace(robot="so101-5B90101464", mode=ArmMode.holding, fault=None,
            active_trip=None, gripper_opening=.02, measured_joints=[1.8, .9, .1, .9, 0.], revision=1)

        class Arm:
            async def state(self):
                if calls:
                    arm_state.fault = fault
                return arm_state

        class Client:
            def __init__(self, *a): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): pass
            async def state(self): return arm_state
            def arm(self, name): return Arm()
            @asynccontextmanager
            async def session(self, **k): yield

        def http(path, data=None):
            if path == "/api/goal":
                goal["id"] = data["goal_id"]
            if path == "/api/execution/check":
                return {"clear": True if not calls else next(clear, True), "reason": "x"}
            if path == "/api/execution":
                return {"state": "stopped", "executor_stop_acknowledged": True}
            if path == "/api/plan":
                return {"status": "ready", "goal_id": "other" if goal_changes else goal["id"]}
            return {"plan": {"status": "ready"}, "age_s": 0, "grid": {"resolution": .05}, "start": [0., .05]}

        async def strokes(count, **kw):
            calls.append(kw)
            if len(calls) <= len(reasons):
                raise ReplanRequired(*reasons[len(calls)-1])

        args = argparse.Namespace(live=True, continuous=True, enable=False, distance=.3, on_obstacle=policy)
        out, code = io.StringIO(), 0
        with mock.patch.object(hebbian_rua, "RuaClient", Client), mock.patch.object(F, "http", http), \
                mock.patch.object(stream_push, "stream_strokes", strokes), \
                mock.patch.object(F, "LATERAL_PRIMITIVE", lateral), \
                mock.patch.object(F.wait_until_clear, "__defaults__", (.25,)), contextlib.redirect_stdout(out):
            try:
                asyncio.run(F.main(args))
            except SystemExit as exc:
                code = exc.code
            except RuntimeError as exc:
                code = str(exc)
        return code, len(calls), out.getvalue()

    def test_continues_after_obstacles_clear(self):
        code, strokes, text = self.run_case([("trajectory_blocked",), ("trajectory_unknown",)])
        self.assertEqual((code, strokes), (0, 3))
        self.assertIn("STATUS: waiting", text)

    def test_flicker_restarts_the_clear_timer(self):
        _, strokes, text = self.run_case([("trajectory_blocked",)], clears=(True, False, True))
        self.assertEqual(strokes, 2)
        self.assertIn("Blocked again", text)

    def test_other_stops_are_final(self):
        for reason in (("requested_stop",), ("camera_stale",), ("goal_changed",), ("trajectory_blocked", "cancel failed")):
            self.assertEqual(self.run_case([reason])[:2], (2, 1), reason)
        self.assertEqual(self.run_case([("trajectory_blocked",)], policy="stop")[:2], (2, 1))

    def test_goal_change_or_fault_while_waiting_ends_run(self):
        self.assertEqual(self.run_case([("trajectory_blocked",)], goal_changes=True)[:2], (2, 1))
        code, strokes, _ = self.run_case([("trajectory_blocked",)], fault="overload")
        self.assertIn("cannot resume", code)
        self.assertEqual(strokes, 1)

    def test_avoid_waits_without_primitive_and_calls_it_when_set(self):
        _, strokes, text = self.run_case([("trajectory_blocked",)], policy="avoid")
        self.assertEqual(strokes, 2)
        self.assertIn("no lateral primitive yet", text)
        moved = []
        async def lateral(client, arm, plan): moved.append(plan)
        self.assertEqual(self.run_case([("trajectory_blocked",)], policy="avoid", lateral=lateral)[1], 2)
        self.assertEqual(len(moved), 1)


if __name__ == "__main__":
    unittest.main()
