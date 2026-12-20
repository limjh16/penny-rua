"""Three linked closed-gripper strokes. Use --live for supervised hardware."""
import argparse
import asyncio
import math

from board_push import *

SPEED = 2.5  # RUA controller ceiling, radians per second
RETURN_SPEED = math.radians(60)
RETURN_LIFT = .020
CONTACT_REACH = .235
FINGER_LEAN = -.17


def linked(count=3):
    down, up = kick_poses(Kinematics(), deck=FLOW.deck_top,
                         **{**PUSH, "press": .0467, "reach": CONTACT_REACH, "lean": FINGER_LEAN})
    _, up = kick_poses(Kinematics(), deck=FLOW.deck_top,
                      **{**PUSH, "press": .0467, "reach": CONTACT_REACH, "lean": FINGER_LEAN,
                         "hover": PUSH["hover"] + RETURN_LIFT})
    near, far = .95, 1.58
    path = [(np.r_[near, TUCK], RETURN_SPEED, 0.),
            (np.r_[near, up[1:]], RETURN_SPEED, None)]
    for i in range(count):
        if i:
            path.append((np.r_[near, up[1:]], RETURN_SPEED, None))
        path.extend([
            (np.r_[near, down[1:]], .6, None),
            (np.r_[far, down[1:]], SPEED, None),
            (np.r_[far, up[1:]], RETURN_SPEED, None),
        ])
    return path


async def execute(model, path):
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm")
        state = await arm.state()
        q = np.array(state.measured_joints)
        if state.mode != ArmMode.holding or state.gripper_opening >= .04:
            raise RuntimeError("Expected powered hold with closed jaw")
        if np.max(abs(q-HOME)) >= .06:
            _, previous_up = kick_poses(Kinematics(), deck=FLOW.deck_top,
                **{**PUSH, "press": .0467, "reach": CONTACT_REACH, "lean": FINGER_LEAN,
                   "hover": PUSH["hover"] + .020})
            expected = np.r_[1.58, previous_up[1:]]
            if np.max(abs(q-expected)) >= .06:
                raise RuntimeError("Expected previous raised sweep-end pose")
            # Lift at the far side before returning across to the near side.
            path = [path[4], *path[1:]]
        check(model, state.measured_joints, state.gripper_opening, path)
        steps = [JobMove(goal=JobJointsGoal(joints=q.tolist()),
                         max_joint_speed=v, gripper_opening=j) for q,v,j in path]
        job = await arm.start_job(steps, purpose="Three linked sweeps, forward 120 and return 60 degrees per second")
        result = await job.wait()
        print(result.phase)
        state = await arm.state()
        print("Final", state.mode, state.measured_joints)
        if not isinstance(result.phase, JobRunCompleted):
            raise RuntimeError("Linked sweeps did not complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    model, path = build(FLOW), linked()
    check(model, HOME, 0., path)
    if args.live:
        asyncio.run(execute(model, path))
    else:
        print("Path checked", len(path), "moves")
