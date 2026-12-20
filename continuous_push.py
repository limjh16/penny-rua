"""Continuous planted strokes, with settling only at raised endpoints."""
import argparse
from pathlib import Path
from linked_push import *
from hebbian_rua.client.contract.server_api import JobWaypoint

CALIBRATION = Path(__file__).with_name("contact_pose.json")


def poses():
    path = linked(1)
    return path[1][0], path[2][0], path[4][0]


def make_steps(near_up, plant, far_up, count):
    far_plant = plant.copy()
    plant = plant.copy()
    plant[0] += .04
    far_plant[0] = far_up[0] - .04
    steps = []
    for _ in range(count):
        lower_time = max(1., 1.875*float(np.max(abs(plant-near_up)))/.6)
        sweep_time = max(.8, 1.875*float(np.max(abs(far_plant-plant)))/SPEED)
        lift_time = max(1., 1.875*float(np.max(abs(far_up-far_plant)))/RETURN_SPEED)
        steps.append(JobMove(
            goal=JobJointsGoal(joints=near_up.tolist()),
            max_joint_speed=RETURN_SPEED, gripper_opening=0.))
        steps.append(JobMove(
            waypoints=[
                JobWaypoint(at=JobJointsGoal(joints=plant.tolist()), at_seconds=lower_time),
                JobWaypoint(at=JobJointsGoal(joints=far_plant.tolist()),
                            at_seconds=lower_time+sweep_time)],
            goal=JobJointsGoal(joints=far_up.tolist()),
            at_seconds=lower_time+sweep_time+lift_time,
            max_joint_speed=SPEED, gripper_opening=0.))
    return steps


async def execute_continuous(count, calibrate):
    import json
    near_up, nominal, far_up = poses()
    model = build(FLOW)
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm")
        state = await arm.state()
        q = np.array(state.measured_joints)
        if state.mode != ArmMode.holding or state.gripper_opening >= .04:
            raise RuntimeError("Expected powered hold and closed jaw")
        if calibrate:
            if np.max(abs(q-nominal)) > .09:
                raise RuntimeError("Expected observed contact pose")
            observed = q.copy()
            observed[0] = nominal[0]
            # Retain a quarter of the prior command error as a small preload.
            plant = observed + .25*(nominal-observed)
            CALIBRATION.write_text(json.dumps({
                "observed_joints": observed.tolist(),
                "plant_joints": plant.tolist(),
                "nominal_joints": nominal.tolist(),
                "description": "Observed stopped-at-contact pose, plus 25 percent of prior residual"
            }, indent=2)+"\n")
        else:
            plant = np.array(json.loads(CALIBRATION.read_text())["plant_joints"])
            if min(np.max(abs(q-p)) for p in [HOME,near_up,far_up,plant]) > .09:
                raise RuntimeError("Unexpected starting pose")
        far_plant = plant.copy()
        far_plant[0] = far_up[0] - .04
        checked_plant = plant.copy()
        checked_plant[0] += .04
        path = []
        for _ in range(count):
            path.extend([(near_up, RETURN_SPEED,0.),(checked_plant,.6,None),
                         (far_plant,SPEED,None),(far_up,RETURN_SPEED,None)])
        check(model,q,state.gripper_opening,path)
        # Test one stroke, then run only the remaining requested strokes.
        for batch in ([1,count-1] if count>1 else [1]):
            steps=make_steps(near_up,plant,far_up,batch)
            job=await arm.start_job(steps,purpose="Continuous contact sweep and lift")
            result=await job.wait()
            print(result.phase,flush=True)
            if not isinstance(result.phase,JobRunCompleted):
                return
        for _ in range(40):
            state=await arm.state()
            if state.mode != ArmMode.moving:
                break
            await asyncio.sleep(.025)
        print("Final",state.mode,state.fault,state.active_trip,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--calibrate-contact",action="store_true")
    parser.add_argument("--count",type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.count<=3:
        parser.error("Choose one to three strokes")
    if args.live:
        asyncio.run(execute_continuous(args.count,args.calibrate_contact))
    else:
        near,plant,far=poses()
        steps=make_steps(near,plant,far,args.count)
        print(len(steps),"moves with",sum(len(s.waypoints) for s in steps),"pass-through waypoints")
