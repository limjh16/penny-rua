import asyncio
import json
import threading
import time
import unittest
from dataclasses import replace
from http.server import ThreadingHTTPServer

import numpy as np

import server
from execution_guard import ExecutionGuard
from planner import Config, Mapper
from rua_execution import GuardedExecution, ReplanRequired


class HttpPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_goal_path_obstacle_executor_cancel_handoff_over_http(self):
        old_mapper, old_guard = server.mapper, server.execution
        mapper = Mapper(replace(Config(), resolution=.1))
        mapper.grid[:] = 1
        mapper.plane = (np.array([0., -1., 0.]), .3, 1.)
        mapper.updated_at, mapper.updated_mono, mapper.frame = time.time(), time.monotonic(), 1
        server.mapper, server.execution = mapper, ExecutionGuard()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        httpd.daemon_threads = True
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        client = GuardedExecution(base_url=f"http://127.0.0.1:{httpd.server_port}")
        canceled = []
        try:
            planned = await client.request("/api/goal", {"goal_id": "http-test", "x": 0., "z": .5})
            self.assertEqual(planned["plan"]["status"], "ready")
            check = await client.request("/api/execution/check", {"remaining_path": [[0., .05], [0., .5]]})
            self.assertTrue(check["clear"])

            async def motion():
                await asyncio.sleep(10)
            async def stop_rua_job():
                canceled.append("job.cancel+wait")
            async def new_obstacle():
                await asyncio.sleep(.05)
                with server.lock:
                    x, z = mapper.cell(0., .3)
                    mapper.grid[z, x] = 3
                    mapper.replan()
                    server.execution.evaluate(mapper)

            obstacle = asyncio.create_task(new_obstacle())
            with self.assertRaises(ReplanRequired) as stopped:
                await client.run(goal_id="http-test", motion=motion, stop=stop_rua_job,
                                 remaining_path=lambda: [[0., .05], [0., .5]])
            await obstacle
            self.assertEqual(stopped.exception.reason, "trajectory_blocked")
            self.assertEqual(canceled, ["job.cancel+wait"])
            state = await client.request("/api/state")
            self.assertEqual(state["plan"]["status"], "ready")
            self.assertTrue(state["execution"]["stop_required"])
            self.assertTrue(state["execution"]["executor_stop_acknowledged"])
            self.assertFalse(state["execution"]["automatic_restart"])
        finally:
            await asyncio.to_thread(httpd.shutdown)
            httpd.server_close()
            thread.join(timeout=1)
            server.mapper, server.execution = old_mapper, old_guard


if __name__ == "__main__":
    unittest.main()
