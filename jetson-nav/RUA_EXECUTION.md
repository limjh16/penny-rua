# RUA supplies goals; this service supplies paths and obstacles

The agreed boundary is:

- RUA / LLM owns the high-level task, exploration decisions and goal selection.
- This Jetson service owns OAK input, floor removal, a local obstacle grid, footprint clearance and a path to the supplied goal.
- RUA owns primitive selection, stroke counts, motion learning and actual execution outside this service.

No primitive-to-distance adapter or stroke model is implemented in the planner. It does not send motor commands or require a RUA listener to accept goals.

## Goal contract

Send `POST http://127.0.0.1:8080/api/goal` with `{ "goal_id":"rua-001", "frame":"camera_ground_local", "x":0.5, "z":2.0 }` and JSON content type. The response contains the path and obstacle grid. Read `GET /api/state` for subsequent coherent updates, or `/api/plan` and `/api/grid` while checking source sequences.

Points are metres right/forward relative to the camera's ground projection. RUA handles camera-to-board and world-to-camera transforms, and resubmits local goals as needed. Unknown, blocked and unreachable goals return an empty route with a status. No movement, goal completion or explored-area coverage is inferred from a route.

## Inspected repository

The checkout `/home/bb/penny-rua` is from https://github.com/limjh16/penny-rua at commit `414c150638477f92a78aa4af62fe1604d1fdedb2`.

Its current physical entry point is `stream_push.py`, which exposes `stream_strokes(count, resume_start=None)` and streams the tuned arm stroke through `RuaClient("http://127.0.0.1:8792")`. The older `penny_agent.py` / `penny_tools.py` use older primitives and simulator observations. Their nominal movement distances are not physical calibration of the current stroke. The hardware report says board displacement was not measured.

The arm is connected to the Jetson. RUA 0.3.0 has now been built from the captured upstream source revision and started as `rua-board.service` on port 8792. The matching captured configuration/calibration files were restored; no EEPROM was rewritten. Read-only feedback verified the expected arm holding without fault/trip. No real stroke was executed by the assistant.

`stream_strokes` now accepts an optional guard callback, leaving its stroke geometry and timing unchanged. The guarded one-stroke test uses the native RUA cancellation API and returns control for replanning after a stop. See [TEST_PIPELINE.md](TEST_PIPELINE.md).
