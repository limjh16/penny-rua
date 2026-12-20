import argparse
import asyncio
import json
import math
import time
from pathlib import Path
import numpy as np
from stream_push import *


async def trial(live,z):
    k=Kinematics();model=build(FLOW)
    base=np.array(json.loads(CALIBRATION.read_text())["plant_joints"])
    base[0]=math.radians(40.)
    plant_position,rotation=k.fk(base)
    out=plant_position[:2]-np.array([.0388,0.]);out/=np.linalg.norm(out)
    lean=float(np.arctan2(rotation[:2,2]@out,-rotation[2,2]))
    record=dict(kind="physical_forward_lift_only_press",pan_deg=40.,target_z_m=z,
        requested_xy_arm_m=plant_position[:2].tolist(),events=[],completed=False)
    dest=Path("results/physical-press-trial.json")
    async with RuaClient("http://127.0.0.1:8792") as client:
        if (await client.state()).robot!="so101-5B90101464":
            raise RuntimeError("Wrong arm")
        arm=client.arm("arm");s=await arm.state()
        if s.mode!=ArmMode.holding or s.fault or s.active_trip or s.active_command or s.interlocks or s.gripper_opening>=.04:
            raise RuntimeError("Expected idle healthy holding arm with closed jaw")
        start=np.array(s.measured_joints)
        if s.tool.position[2]<-.05:
            raise RuntimeError("Expected raised start; do not reposition while pressing")
        align=start.copy();align[0]=base[0]
        goals=[align]
        seed=align.copy()
        for height in (-.060,-.085,z):
            p=plant_position.copy();p[2]=height
            seed,error=k.ik(p,lean,seed,float(base[4]))
            if error>.0005:
                raise RuntimeError("Press IK failed")
            goals.append(seed.copy())
        check(model,start,s.gripper_opening,[(q,.25,None) for q in goals])
        guard=Sweep(model)
        previous=align.copy()
        guard.check([*start,0.]);guard.check([*align,0.])
        for goal in goals[1:]:
            ap,_=k.fk(previous);bp,_=k.fk(goal)
            seed=previous.copy()
            for u in np.linspace(0,1,61):
                seed,error=k.ik(ap+u*(bp-ap),lean,seed,float(base[4]))
                if error>.0005:
                    raise RuntimeError("Vertical press path unreachable")
                guard.check([*seed,0.])
            previous=goal.copy()
        print(json.dumps(dict(preflight="passed",live=live,pan_deg=40.,
            target_tool_m=k.fk(goals[-1])[0].tolist(),clearance_mm=(guard.minimum*1000).tolist())),flush=True)
        if not live:
            return
        async with client.session(client="penny-lift-only-press",record=False):
            fresh=await arm.state()
            if np.max(abs(np.array(fresh.measured_joints)-start))>.025 or fresh.active_command:
                raise RuntimeError("Pose changed after preflight")
            async with arm.interactive_job(max_joint_speed=.35) as job:
                streamer=StrokeStream(job,arm,model,start)
                for i,goal in enumerate(goals):
                    await streamer.move(goal,.35 if i==0 else .25,vertical=i>0)
                    state=await arm.state()
                    row=dict(stage=["align_raised","approach","near_floor","press"][i],
                        unix_s=time.time(),state=state.model_dump(mode="json"))
                    record["events"].append(row)
                    dest.write_text(json.dumps(record,indent=2,default=str)+"\n")
                    print(json.dumps(dict(stage=row["stage"],tool=state.tool.position,
                        effort=state.measured_joint_efforts,mode=str(state.mode),fault=str(state.fault))),flush=True)
                    if state.fault or state.active_trip or state.mode not in (ArmMode.holding,ArmMode.moving):
                        raise RuntimeError("Press interrupted; no deeper command")
                await job.hold()
            result=await job.wait()
            await asyncio.sleep(.6)
            after=await arm.state()
            record.update(completed=isinstance(result.phase,JobRunCompleted),outcome=str(result.phase),
                          after=after.model_dump(mode="json"),finished_unix_s=time.time())
            dest.write_text(json.dumps(record,indent=2,default=str)+"\n")
            print("Final",result.phase,after.mode,after.fault,after.active_trip,
                  "tool",after.tool.position,"effort",after.measured_joint_efforts,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true")
    p.add_argument("--z",type=float,default=-.100)
    args=p.parse_args()
    if not -.110<=args.z<=-.090:
        p.error("Initial press target must be between -90 and -110 mm")
    asyncio.run(trial(args.live,args.z))
