# Forward goal → guarded RUA motion

Everything runs on the Jetson. The Mac needs SSH or the browser at http://192.168.55.2:8080.

## 1. Read-only check

```sh
/home/bb/penny-motion/forward-test
```

This reads the planner and the actual RUA arm state. It does not submit a goal, enable motors or move. Verify robot `so101-5B90101464`, fresh camera data, no fault/trip, a closed gripper, and the expected physical pose. The pre-existing stroke must recognize its initial pose; this test never moves the arm into a start pose or clears a fault automatically.

## 2. Try just the forward plan

Use **Plan forward 0.5 m** in the browser, or:

```sh
curl -X POST http://127.0.0.1:8080/api/goal \
  -H 'Content-Type: application/json' \
  -d '{"goal_id":"forward-test","x":0,"z":0.5}'
curl http://127.0.0.1:8080/api/plan
```

`x=0,z=0.5` is a point half a metre forward from the camera's ground projection. A goal request only plans. It does not start hardware.

## 3. Explicit one-stroke hardware test

With the board's path and arm workspace clear, a supervising person present, and the power cutoff accessible:

```sh
/home/bb/penny-motion/forward-test --live
```

If RUA reports disabled, `--live --enable` explicitly enables a hold at the measured pose before the test. Enabling does not bypass RUA preflight or the primitive's recognized-start-pose check. The test refuses a reported fault/trip, wrong robot, non-default debug start, invalid path, unknown space, or a blocked straight corridor. If the planned path requires a detour, a forward-only primitive cannot execute it.

This submits the forward goal, checks the current straight corridor, reuses **one existing tuned forward stroke**, and attaches its RUA job to the execution stop guard. One stroke is a full plumbing test, not a claim to travel 0.5m or arrive at the goal. Distance per stroke is still empirical. The guarded code is an optional callback in `penny-rua/stream_push.py`; kinematics, calibrated poses and timing are unchanged.

The arm's stop does not brake the unpowered skateboard. Allow room for coasting. This test does not certify collision avoidance or cover obstacles outside the camera view.

## Stop and replan behavior

The service monitors the registered **executing** path against fresh grids. A new A* detour cannot silently replace that path. An obstacle, unknown cell, changed goal/configuration, missing floor, stale camera, or missing execution heartbeat latches `stop_required`.

The RUA helper stops producing targets, cancels the durable RUA job and waits for its terminal result. Only then does it acknowledge cancellation to the guard. It raises `ReplanRequired` so the agent can query `/api/plan` or `/api/state`. It never starts a replacement primitive itself. A new execution requires explicit registration and acknowledgement of the previous stop.

**Request RUA stop** in the browser requests the same latched stop for a registered execution. It is not a physical emergency stop and cannot stop unregistered RUA jobs. Use RUA's own stop or the power cutoff for those.

## General trajectory integration

`rua_execution.GuardedExecution.run()` wraps an existing interactive RUA job. Supply a motion coroutine, a stop callback that cancels **and waits for** the job, and a provider for its remaining path in the camera's current ground frame. The helper sends updates every 0.1s. An update gap of 0.6s stops the guard. Camera staleness is 1.5s; obstacle detection is limited by the roughly 3–4Hz depth/map updates and processing latency.

For a curved or world-fixed route, the executor must reproject the actual remaining trajectory using current pose. Do not heartbeat with a freshly rerouted planner path. The forward smoke test instead protects a fixed **body-relative forward corridor** while a forward-only stroke runs; it does not pretend to track world displacement or arrival.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/execution/check` | Non-arming check of `{remaining_path:[[x,z],...]}` against current map |
| `POST /api/execution` | Register `{goal_id,sequence,config_version,remaining_path}` before motion |
| `GET /api/execution` | Current execution, stop latch, reason and cancellation acknowledgement |
| `POST /api/execution/update` | Refresh `{execution_id,remaining_path}` in the current camera frame |
| `POST /api/execution/stop` | Latch a stop for `{execution_id}` |
| `POST /api/execution/stopped` | Executor acknowledges terminal RUA cancellation |
| `POST /api/execution/finish` | Mark a normal completed execution |

This wrapper is intended for the existing interactive stroke. Its live connection/input watchdogs also stop the interactive job if the executor dies. A detached batch job can survive its client process and needs an independent cancellation supervisor; this test does not launch detached batch jobs.

The guard applies to registered executions using this wrapper. Other RUA runs are not retroactively guarded. The live test refuses an already-moving arm and never takes over another job.

## Runtime

`rua-board.service` runs the source-built RUA 0.3.0 server on loopback port 8792 using the captured profiles and matching serial calibration. It never enables motors or submits a stroke on startup. The original controller and calibration limits are retained. No EEPROM was rewritten.

The motion venv is isolated at `/home/bb/penny-motion/.venv` and uses `/usr/bin/python3` 3.12.3. The published SDK needs deferred annotations under Python 3.12. After syncing its environment, reapply the local compatibility fix:

```sh
cd /home/bb/penny-motion
UV_PYTHON_DOWNLOADS=never /home/bb/.local/bin/uv sync --frozen --python /usr/bin/python3
.venv/bin/python /home/bb/jetson-nav/fix_rua_python312.py
```

The fix only adds `from __future__ import annotations` and atomically replaces the installed file, preserving uv's cached wheel. No Python interpreter is downloaded. Camera media is supplied by the separate OAK mapping service; the RUA media companion is not required by this test's jobs and has not been built.
