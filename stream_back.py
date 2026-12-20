import json

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ArmMode, JobRunCompleted

from stream_push import (
    CALIBRATION, FLOW, HOME, LIFT_SPEED, SPEED, SWEEP_START, TUCK,
    SIDE_SIGN, Kinematics, SideSweep, StrokeStream, bowl_plan, build, check, poses,
    recovery_plan, split_bowl_timing, sweep_shape,
)


def backward_cycle(toward="left"):
    near_up, nominal, far_up = poses()
    calibration = json.loads(CALIBRATION.read_text())
    plant = np.array(calibration["plant_joints"])
    starts = [HOME, nominal, near_up.copy(), far_up.copy(), plant.copy()]
    if "previous_raised_joints" in calibration:
        starts.append(np.array(calibration["previous_raised_joints"]))
    k = Kinematics()
    plant[0] = SWEEP_START
    contact, rotation = k.fk(plant)
    raised = contact.copy()
    raised[2] = k.fk(near_up)[0][2]
    radial = contact[:2]-np.array([.0388, 0.])
    lean = float(np.arctan2(np.dot(rotation[:2, 2], radial/np.linalg.norm(radial)),
                            -rotation[2, 2]))
    near_up, error = k.ik(raised, lean, near_up, float(plant[4]))
    if error > .0005:
        raise RuntimeError("Unable to align backward stroke above contact")
    far_up = near_up.copy()
    far_up[0], arc_start = sweep_shape(k, toward)
    model = build(FLOW)
    bowl_samples, _ = bowl_plan(plant, far_up, model, arc_start, toward)
    push_end, exit_samples, _ = split_bowl_timing(bowl_samples, arc_start)
    recovery, duration = recovery_plan(exit_samples, near_up, model, toward)
    approach = recovery[::-1].copy()
    starts.extend([near_up, far_up, plant, push_end])

    guard = SideSweep(model, toward)
    for q in approach:
        guard.check([*q, 0.])
    guard.check([*plant, 0.])
    seed = plant.copy()
    for u in np.linspace(0, 1, 101):
        seed, error = k.ik(contact+u*(raised-contact), lean, seed, float(plant[4]))
        if error > .0005:
            raise RuntimeError("Backward stroke's vertical lift is unreachable")
        guard.check([*seed, 0.])
    return near_up, plant, approach, duration, model, starts


async def stream_backward(count=1, resume_start=None, guard_job=None, continuous=False,
                          toward="left", on_stroke=None):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Backward stroke count must be a positive integer")
    if continuous and guard_job is None:
        raise ValueError("Continuous backward motion requires a cancellation guard")
    near_up, plant, approach, duration, model, starts = backward_cycle(toward)
    sign = SIDE_SIGN[toward]
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        if (await client.state()).robot != "so101-5B90101464":
            raise RuntimeError("Wrong robot for backward strokes")
        arm = client.arm("arm")
        state = await arm.state()
        q = np.array(state.measured_joints)*sign
        if state.mode != ArmMode.holding or state.fault or state.active_trip or state.gripper_opening >= .04:
            raise RuntimeError("Backward strokes require healthy powered hold and a closed gripper")
        if resume_start is not None:
            resume_start = np.array(resume_start)*sign
            if np.max(abs(q-np.array(resume_start))) > .03:
                raise RuntimeError("Pose changed before backward motion started")
            starts.append(np.array(resume_start))
        if min(np.max(abs(q-p)) for p in starts) > .12:
            raise RuntimeError("Unexpected backward initial pose; home first")
        if np.max(abs(q-HOME)) < .06:
            entry = [(np.r_[SWEEP_START, TUCK], SPEED, None)]
        else:
            initial_up = near_up.copy()
            initial_up[0] = q[0]
            entry = [(initial_up, LIFT_SPEED, None)]
        entry.append((near_up, SPEED, None))
        check(model, q*sign, state.gripper_opening, [(g*sign, v, o) for g, v, o in entry])

        async with arm.interactive_job(max_joint_speed=SPEED) as job:
            async def produce():
                streamer = StrokeStream(job, arm, model, q, toward)
                for goal, speed, _ in entry:
                    if np.max(abs(streamer.q-goal)) > 1e-6:
                        await streamer.move(goal, speed)
                stroke = 0
                while continuous or stroke < count:
                    await streamer.bowl(approach, duration)
                    await streamer.move(plant, SPEED)
                    await streamer.move(near_up, LIFT_SPEED, vertical=True)
                    stroke += 1
                    print("Backward stroke lifted", stroke, flush=True)
                    if on_stroke is not None:
                        on_stroke(stroke)
                await job.hold()

            print("RUA backward job:", job.id, flush=True)
            try:
                if guard_job is None:
                    await produce()
                else:
                    await guard_job(job, produce)
            except BaseException:
                await job.cancel()
                await job.wait()
                raise
        result = await job.wait()
        if not isinstance(result.phase, JobRunCompleted):
            raise RuntimeError(f"Backward job did not complete: {result.phase}")
        return result
