"""One arm 3 stroke from powered tuck. Default only checks the path."""
import argparse
import asyncio

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode, JobJointsGoal, JobMove, JobRunCompleted,
)
from pennysim.board import build
from pennysim.clearance import Sweep
from pennysim.flow import FLOW, PUSH, TUCK
from pennysim.rig import Kinematics
from pennysim.skate import kick_poses

OPEN = 0.5
REACH = 0.300  # shorter lever for the right-side push
HEIGHT = 0.001  # nominal tool centre above the floor, in metres
HOME = np.r_[0., TUCK]


def stroke(height=HEIGHT, reach=REACH):
    if not 0 < height < PUSH["hover"]:
        raise ValueError("Contact target must be above the floor and below hover")
    down, up = kick_poses(Kinematics(), deck=FLOW.deck_top, **{**PUSH, "press": -height, "reach": reach})
    # Open on the outward reach, close while retracting well above the floor.
    return [
        (np.r_[.95, TUCK], .6, None),
        (np.r_[.95, up[1:]], .6, OPEN),
        (np.r_[.95, down[1:]], .35, None),
        (np.r_[1.42, down[1:]], .8, None),
        (np.r_[1.42, up[1:]], .4, None),
        (np.r_[1.42, TUCK], .6, 0.),
        (HOME, .6, None),
    ]


def check(model, start, opening, path):
    # Bound independent jaw timing by sampling the full opening range.
    # Inflate clearance by the jaw travel between adjacent samples.
    guard = Sweep(model)
    guard.buffer += .002
    for goal, _, target in path:
        end = opening if target is None else target
        lo, hi = max(0., min(opening, end)-.04), min(1., max(opening, end)+.04)
        for jaw in np.linspace(lo, hi, int(np.ceil((hi-lo)*1.5/.025))+1):
            guard.previous = None
            guard.check([*start, jaw*1.5])
            guard.check([*goal, jaw*1.5])
        start, opening = goal, end


async def run(model, path):
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        if (await client.state()).robot != "so101-5B90101464":
            raise RuntimeError("Expected board arm 3")
        arm = client.arm("arm")
        last, opening = HOME, 0.
        for i in range(len(path)+1):
            state = await arm.state()
            for _ in range(40):
                if state.mode != ArmMode.moving:
                    break
                await asyncio.sleep(.025)
                state = await arm.state()
            if i == 0 and state.mode == ArmMode.holding and np.max(abs(np.asarray(state.measured_joints)-path[0][0])) < .06 and state.gripper_opening < .04:
                last = path[0][0]
                continue
            q = np.asarray(state.measured_joints)
            if not (state.mode == ArmMode.holding and np.max(abs(q-last)) < .06
                    and abs(state.gripper_opening-opening) < .04):
                raise RuntimeError(f"Unexpected feedback at step {i}: {state.mode}, {q}, jaw {state.gripper_opening}")
            if i == len(path):
                print("Returned to powered tuck")
                return
            goal, speed, jaw = path[i]
            check(model, q, state.gripper_opening, [path[i]])
            step = JobMove(goal=JobJointsGoal(joints=goal.tolist()),
                           max_joint_speed=speed, gripper_opening=jaw)
            job = await arm.start_job([step], purpose=f"Board push {i+1}/7")
            result = await job.wait()
            if not isinstance(result.phase, JobRunCompleted):
                raise RuntimeError(str(result.phase))
            last = goal
            if jaw is not None:
                opening = jaw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Move the supervised physical board arm")
    args = parser.parse_args()
    model, path = build(FLOW), stroke()
    check(model, HOME, 0., path)
    print("Nominal equipment clearance passed")
    if args.live:
        asyncio.run(run(model, path))
