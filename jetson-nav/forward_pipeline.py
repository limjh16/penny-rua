import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, "/home/bb/penny-rua")
sys.path.insert(0, "/home/bb/jetson-nav")


def http(path, data=None):
    kwargs = {} if data is None else {"data": json.dumps(data).encode(),
                                      "headers": {"Content-Type": "application/json"}}
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080"+path, **kwargs), timeout=3) as r:
        return json.load(r)


def interrupted_stroke_pose(q):
    import numpy as np
    from stream_push import CALIBRATION, HOME, SWEEP_END, SWEEP_START, poses
    q = np.asarray(q, float)
    if q[0] < -.12:
        q = q*np.array([-1., 1., 1., 1., -1.])
    plant = np.array(json.loads(CALIBRATION.read_text())["plant_joints"])
    up = poses()[0]
    tuck = np.array(HOME)
    if -.12 <= q[0] <= SWEEP_START+.12 and np.max(abs(q[1:]-tuck[1:])) <= .12:
        return True
    envelope = np.array([plant[1:], up[1:], tuck[1:]])
    return bool(SWEEP_START-.12 <= q[0] <= SWEEP_END+.12
                and np.all(q[1:] >= envelope.min(axis=0)-.12)
                and np.all(q[1:] <= envelope.max(axis=0)+.12))


async def home_before_forward(arm):
    import numpy as np
    from hebbian_rua.client.contract.server_api import ArmMode, JobJointsGoal, JobMove, JobRunCompleted
    from stream_push import HOME, FLOW, build, check

    state = await arm.state()
    if state.mode != ArmMode.holding or state.fault or state.active_trip:
        raise RuntimeError(f"Cannot home from {state.mode}: {state.fault} {state.active_trip}")
    q = np.array(state.measured_joints)
    if np.max(abs(q-HOME)) < .06 and state.gripper_opening < .04:
        print("Arm already at forward home", flush=True)
        return
    tucked = np.array(HOME, copy=True)
    tucked[0] = q[0]
    path = [(tucked, .6, 0.), (np.array(HOME, copy=True), .6, None)]
    check(build(FLOW), q, state.gripper_opening, path)
    steps = [JobMove(goal=JobJointsGoal(joints=goal.tolist()),
                     max_joint_speed=speed, gripper_opening=opening)
             for goal, speed, opening in path]
    print("STATUS: homing", flush=True)
    print("Tucking at the current pan, then returning to forward home", flush=True)
    job = await arm.start_job(steps, purpose="Home arm before continuous forward motion")
    try:
        result = await job.wait()
    except BaseException:
        await job.cancel()
        await job.wait()
        raise
    if not isinstance(result.phase, JobRunCompleted):
        raise RuntimeError(f"Startup home did not complete: {result.phase}")
    deadline = time.monotonic()+3.
    while True:
        after = await arm.state()
        if after.fault or after.active_trip:
            raise RuntimeError(f"Startup home stopped: {after.fault} {after.active_trip}")
        error = float(np.max(abs(np.array(after.measured_joints)-HOME)))
        if after.mode == ArmMode.holding and error <= .12 and after.gripper_opening < .04:
            break
        if time.monotonic() > deadline:
            raise RuntimeError("Startup home did not reach the forward starting pose: "
                               f"{after.mode}, joint error {error:.3f} rad, gripper {after.gripper_opening:.3f}")
        await asyncio.sleep(.05)
    print("Forward home reached", flush=True)


OBSTACLE_REASONS = {"trajectory_blocked", "trajectory_unknown"}
NOT_READY = "No matching fresh ready plan"
CLEAR_HOLD_S = 2.

async def settled_state(arm, timeout=3.):
    from hebbian_rua.client.contract.server_api import ArmMode
    deadline = time.monotonic()+timeout
    previous, still = None, 0
    while True:
        state = await arm.state()
        if state.fault or state.active_trip or state.mode not in (ArmMode.holding, ArmMode.moving):
            raise RuntimeError(f"Arm cannot back up: {state.mode} {state.fault} {state.active_trip}")
        joints = list(state.measured_joints)
        moved = previous is None or max(abs(a-b) for a, b in zip(joints, previous)) > .005
        still = 0 if moved or state.mode != ArmMode.holding else still+1
        if still >= 3:
            return state
        if time.monotonic() > deadline:
            raise RuntimeError("Arm did not settle before backing up")
        previous = joints
        await asyncio.sleep(.1)


OTHER = {"left": "right", "right": "left"}
LOOK_AHEAD_M, LOOK_ASIDE_M = 1., .6


async def ensure_side(arm, toward):
    state = await settled_state(arm)
    pan = state.measured_joints[0]*(1 if toward == "left" else -1)
    if pan < -.12:
        print("Switching the arm to its", "right" if toward == "left" else "left", "side", flush=True)
        await home_before_forward(arm)


async def obstacle_side(samples=3):
    left = right = 0.
    for i in range(samples):
        if i:
            await asyncio.sleep(.1)
        grid = http("/api/grid")
        width, size, cells = grid["width"], grid["resolution"], grid["cells"]
        for row in range(min(grid["height"], int(LOOK_AHEAD_M/size))):
            weight = 1/max(.2, (row+.5)*size)
            for column in range(width):
                x = (column+.5-width/2)*size
                if abs(x) <= LOOK_ASIDE_M and cells[row*width+column] == 2:
                    if x < 0:
                        left += weight
                    else:
                        right += weight
    print(f"Obstacle weight: left {left:.0f}, right {right:.0f}", flush=True)
    if left+right == 0:
        return None
    if abs(left-right) < .2*(left+right):
        return "ahead"
    return "left" if left > right else "right"


async def steer_around(client, arm, plan, toward):
    from backward_pipeline import FrontCleared, retreat_until_clear
    from stream_back import stream_backward
    await settled_state(arm)
    goal = plan.get("goal") or [0., .3]
    lookahead = max(.3, min(1., float(goal[1])))
    side = await obstacle_side()
    if side is None:
        if http("/api/execution/check", {"remaining_path": [[0., .05], [0., lookahead]]})["clear"]:
            print("Lane already clear; not backing up", flush=True)
            return toward
        heading, retreat, minimum = toward, toward, 0
    else:
        heading = OTHER[toward] if side == "ahead" else OTHER[side]
        retreat, minimum = OTHER[heading], 1
    print(f"Obstacle {side or 'not located'}: backing up {retreat}, then forward {heading}", flush=True)
    await ensure_side(arm, retreat)
    state = await settled_state(arm)
    if not interrupted_stroke_pose(state.measured_joints):
        raise RuntimeError("Cannot start obstacle retreat outside the stroke envelope")
    print("STATUS: backing_up", flush=True)
    done = [0]
    def on_stroke(count):
        done[0] = count
    async def guard(job, produce):
        await retreat_until_clear(job, produce, lookahead, ready=lambda: done[0] >= minimum)
    try:
        await stream_backward(1, resume_start=state.measured_joints, guard_job=guard, continuous=True,
                              toward=retreat, on_stroke=on_stroke)
    except FrontCleared:
        print("Front clear; retreat stopped", flush=True)
    return heading


LATERAL_PRIMITIVE = steer_around


async def wait_until_clear(arm, goal_id, corridor, hold_s=CLEAR_HOLD_S):
    from hebbian_rua.client.contract.server_api import ArmMode
    print("STATUS: waiting", flush=True)
    print("Waiting for the lane to clear", flush=True)
    clear_since = None
    while True:
        robot = await arm.state()
        if robot.fault or robot.active_trip or robot.mode not in (ArmMode.holding, ArmMode.moving):
            raise RuntimeError(f"Arm cannot resume: {robot.mode} {robot.fault} {robot.active_trip}")
        execution = http("/api/execution")
        if execution["state"] == "active" or (execution["state"] == "stopped"
                                               and not execution["executor_stop_acknowledged"]):
            raise RuntimeError("Previous execution is not retired; not resuming")
        plan = http("/api/plan")
        if plan["goal_id"] != goal_id:
            print("Goal changed while waiting; run ended", flush=True)
            raise SystemExit(2)
        clear = (http("/api/execution/check", {"remaining_path": corridor})["clear"]
                 and plan["status"] == "ready" and robot.mode == ArmMode.holding)
        now = time.monotonic()
        if not clear:
            if clear_since is not None:
                print("Blocked again; still waiting", flush=True)
            clear_since = None
        elif clear_since is None:
            clear_since = now
            print(f"Lane clear; continuing in {hold_s:g} s", flush=True)
        elif now-clear_since >= hold_s:
            if not interrupted_stroke_pose(robot.measured_joints):
                raise RuntimeError("Arm is outside the stroke; home it before continuing")
            return
        await asyncio.sleep(.1)


async def main(args):
    from hebbian_rua import RuaClient
    from hebbian_rua.client.contract.server_api import ArmMode
    from rua_execution import GuardedExecution, ReplanRequired
    from stream_push import stream_strokes

    state = http("/api/state")
    print("Planner:", state["plan"]["status"], "camera age:", state["age_s"],
          "cell size:", state["grid"]["resolution"])
    async with RuaClient("http://127.0.0.1:8792") as client:
        robot = await client.state()
        if robot.robot != "so101-5B90101464":
            raise RuntimeError(f"Wrong robot: {robot.robot}")
        arm = client.arm("arm")
        measured = await arm.state()
        print("RUA:", robot.robot, measured.mode, "fault:", measured.fault,
              "trip:", measured.active_trip, "gripper:", measured.gripper_opening,
              "joints:", measured.measured_joints)
        if not args.live:
            print("Read-only check complete. No goal, enable or movement was sent.")
            return
        if measured.mode == ArmMode.moving:
            raise RuntimeError("Arm is already executing a movement; wait for holding before this test")
        if state["start"] != [0., .05]:
            raise RuntimeError("The test requires the camera planning start [0,0.05]; remove any debug start override")
        if measured.fault or measured.active_trip:
            raise RuntimeError("Resolve the reported RUA fault/trip first; this test never clears it")

        leftover = http("/api/execution")
        if leftover["state"] == "stopped" and not leftover["executor_stop_acknowledged"]:
            http("/api/execution/stopped", {"execution_id": leftover["execution_id"]})
            print("Cleared the stop left by the previous run", flush=True)

        can_wait = args.continuous and args.on_obstacle != "stop"
        goal_id = "forward-test-"+str(uuid.uuid4())
        state = http("/api/goal", {"goal_id": goal_id, "x": 0., "z": args.distance,
                                    "frame": "camera_ground_local"})
        initial_wait = state["plan"]["status"] != "ready"
        if initial_wait and not can_wait:
            raise RuntimeError("No executable path: "+state["plan"]["status"])

        corridor = [[0., .05], [0., args.distance]]
        checked = http("/api/execution/check", {"remaining_path": corridor})
        initial_wait = initial_wait or not checked["clear"]
        if not checked["clear"] and not can_wait:
            raise RuntimeError("Straight push refused: "+checked["reason"]+"; a detour requires a different RUA primitive")

        guard = GuardedExecution()
        async def guard_job(job, produce):
            print("STATUS: moving", flush=True)
            print("RUA job:", job.id, "continuous forward strokes;" if args.continuous else "one forward stroke;", "live stop interlock enabled", flush=True)
            async def cancel_and_wait():
                await job.cancel()
                await job.wait()
            return await guard.run(goal_id=goal_id, motion=produce, stop=cancel_and_wait,
                                   remaining_path=lambda: corridor)

        async with client.session(record=False):
            if measured.mode != ArmMode.holding:
                if not args.enable:
                    raise RuntimeError("Arm is not holding. To enable its current pose explicitly, use --live --enable")
                if measured.mode != ArmMode.disabled:
                    raise RuntimeError(f"Enable refused from {measured.mode}; inspect RUA state first")
                enabled = await arm.enable(expected_revision=measured.revision)
                if not enabled.completed:
                    raise RuntimeError(f"RUA refused enable: {enabled}")
            await home_before_forward(arm)
            resumed = False
            toward = args.toward
            if initial_wait:
                await wait_until_clear(arm, goal_id, corridor)
                resumed = True
            while True:
                try:
                    await ensure_side(arm, toward)
                    print("Forward", toward, flush=True)
                    if not args.continuous:
                        await stream_strokes(1, guard_job=guard_job, toward=toward)
                        break
                    joints = (await arm.state()).measured_joints
                    resume = joints if interrupted_stroke_pose(joints) else None
                    await stream_strokes(2, resume_start=resume, guard_job=guard_job, continuous=True, toward=toward)
                    break
                except ReplanRequired as exc:
                    print("STOP / REPLAN:", exc, flush=True)
                    obstacle = exc.reason in OBSTACLE_REASONS or exc.reason == NOT_READY
                    if not (args.continuous and args.on_obstacle != "stop" and obstacle and exc.stop_error is None):
                        print(json.dumps(http("/api/plan")), flush=True)
                        raise SystemExit(2)
                except urllib.error.HTTPError as exc:
                    if not (can_wait and exc.code == 409):
                        raise
                    print("Guard refused to start:", exc.read().decode(errors="replace")[:200], flush=True)
                    await wait_until_clear(arm, goal_id, corridor)
                    resumed = True
                    continue
                if args.on_obstacle in ("avoid", "backward"):
                    if LATERAL_PRIMITIVE is None:
                        print("Avoid mode: no lateral primitive yet, waiting instead", flush=True)
                    else:
                        toward = await LATERAL_PRIMITIVE(client, arm, http("/api/plan"), toward)
                await wait_until_clear(arm, goal_id, corridor)
                resumed = True
        print("One-stroke pipeline test completed. Distance travelled and goal arrival are not measured.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="execute one real, supervised forward stroke")
    parser.add_argument("--continuous", action="store_true", help="with --live: repeat strokes until the map guard or a stop interrupts")
    parser.add_argument("--on-obstacle", choices=("wait", "avoid", "backward", "stop"), default="wait",
                        help="continuous runs: wait for a clear lane, back up and steer around (avoid or backward), or stop")
    parser.add_argument("--toward", choices=("left", "right"), default="left",
                        help="left: the tuned stroke; right: its mirror image on the arm's left side")
    parser.add_argument("--enable", action="store_true", help="explicitly enable at the current pose before the stroke")
    parser.add_argument("--distance", type=float, default=.3, help="forward goal and guard lookahead in metres")
    args = parser.parse_args()
    if not .3 <= args.distance <= 1.:
        parser.error("distance must be between 0.3 and 1.0 metres for this one-stroke test")
    if args.enable and not args.live:
        parser.error("--enable requires --live")
    if args.continuous and not args.live:
        parser.error("--continuous requires --live")
    asyncio.run(main(args))
