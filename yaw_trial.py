import argparse
import asyncio
import json
import math
import subprocess
import time
from pathlib import Path
import numpy as np
from stream_push import *

NAV_PYTHON="/home/bb/jetson-nav/.venv/bin/python"


async def vision(*args):
    def read():
        p=subprocess.run([NAV_PYTHON,"vision_yaw.py",*map(str,args)],capture_output=True,text=True,timeout=12.)
        if p.returncode not in (0,2):
            raise RuntimeError(p.stderr)
        return json.loads(p.stdout.strip().splitlines()[-1])
    return await asyncio.to_thread(read)


async def trial(live,degrees):
    near,_,_=poses()
    calibration=json.loads(CALIBRATION.read_text())
    plant=np.array(calibration["plant_joints"])
    plant[0]=SWEEP_START
    k=Kinematics()
    p,rot=k.fk(plant)
    raised=p.copy(); raised[2]=k.fk(near)[0][2]
    radial=p[:2]-np.array([.0388,0.]); radial/=np.linalg.norm(radial)
    lean=float(np.arctan2(rot[:2,2]@radial,-rot[2,2]))
    near,error=k.ik(raised,lean,near,float(plant[4]))
    if error>.0005:
        raise RuntimeError("Hover IK failed")
    end=plant.copy(); end[0]+=math.radians(degrees)
    if not SWEEP_START<=end[0]<=SWEEP_END:
        raise RuntimeError("Requested arc is outside established sweep range")
    up=near.copy(); up[0]=end[0]
    model=build(FLOW)
    record=dict(kind="physical_ground_contact_yaw_trial",commanded_pan_sweep_deg=degrees,
                phase="preflight",events=[],started_unix_s=time.time(),completed=False)
    pathfile=Path("results/physical-yaw-trial.json")
    async with RuaClient("http://127.0.0.1:8792") as client:
        if (await client.state()).robot!="so101-5B90101464":
            raise RuntimeError("Wrong arm")
        arm=client.arm("arm")
        s=await arm.state()
        if s.mode!=ArmMode.holding or s.fault or s.active_trip or s.active_command or s.interlocks or s.gripper_opening>=.04:
            raise RuntimeError("Expected idle healthy hold with closed gripper")
        q=np.array(s.measured_joints)
        initial=near.copy(); initial[0]=q[0]
        path=[(initial,SPEED,None),(near,SPEED,None),(plant,SPEED,None),
              (end,.35,None),(up,SPEED,None)]
        check(model,q,s.gripper_opening,path)
        guard=Sweep(model)
        for top,bottom in ((near,plant),(up,end)):
            top_p,_=k.fk(top); bottom_p,_=k.fk(bottom)
            seed=top.copy()
            guard.previous=None
            for u in np.linspace(0,1,101):
                seed,error=k.ik(top_p+u*(bottom_p-top_p),lean,seed,float(plant[4]))
                if error>.0005:
                    raise RuntimeError("Vertical path IK failed")
                guard.check([*seed,0.])
        print(json.dumps(dict(preflight="passed",live=live,pan_sweep_deg=degrees,
            plant_tool_m=p.tolist(),hover_tool_m=raised.tolist(),initial_joints=q.tolist())),flush=True)
        if not live:
            return
        async with client.session(client="penny-contact-yaw-trial",record=False):
            fresh=await arm.state()
            if np.max(abs(np.array(fresh.measured_joints)-q))>.025 or fresh.active_command:
                raise RuntimeError("Arm moved after preflight")
            async with arm.interactive_job(max_joint_speed=SPEED) as job:
                streamer=StrokeStream(job,arm,model,q)
                async def event(name):
                    state=await arm.state()
                    row=dict(phase=name,time_unix_s=time.time(),state=state.model_dump(mode="json"))
                    record["phase"]=name
                    record["events"].append(row)
                    pathfile.write_text(json.dumps(record,indent=2,default=str)+"\n")
                    print(json.dumps(dict(phase=name,tool=state.tool.position,joints=state.measured_joints,
                        effort=state.measured_joint_efforts,mode=str(state.mode),fault=str(state.fault))),flush=True)
                    if state.mode not in (ArmMode.holding,ArmMode.moving) or state.fault or state.active_trip:
                        raise RuntimeError("Trial interrupted by arm state")
                try:
                    await streamer.move(initial,SPEED)
                    await streamer.move(near,SPEED)
                    await job.hold()
                    await event("hover_before_contact")
                    record["vision_reference"]=await vision("--capture",".tools/tmp/contact-yaw-before.npz")
                    if not record["vision_reference"]["valid"]:
                        raise RuntimeError("No valid camera reference; no contact attempted")
                    print("Descending to the established floor-contact target",flush=True)
                    await streamer.move(plant,SPEED,vertical=True)
                    await event("plant_target_reached")
                    await streamer.move(end,.35)
                    await event("contact_sweep_finished")
                    await streamer.move(up,SPEED,vertical=True)
                    await job.hold()
                    await event("lifted_after_contact")
                    record["vision_result"]=await vision("--compare",".tools/tmp/contact-yaw-before.npz")
                    print("VISION",json.dumps(record["vision_result"]),flush=True)
                except BaseException as exc:
                    record["error"]=repr(exc)
                    record["phase"]="interrupted"
                    pathfile.write_text(json.dumps(record,indent=2,default=str)+"\n")
                    await job.hold()
                    raise
            result=await job.wait()
            record["outcome"]=str(result.phase)
            record["completed"]=isinstance(result.phase,JobRunCompleted)
            after=await arm.state()
            record["after"]=after.model_dump(mode="json")
            record["finished_unix_s"]=time.time()
            pathfile.write_text(json.dumps(record,indent=2,default=str)+"\n")
            print("Trial finished",result.phase,"final",after.mode,after.fault,after.active_trip,flush=True)
            if not record["completed"]:
                raise RuntimeError("Trial job did not complete")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--degrees",type=float,default=5.)
    args=parser.parse_args()
    if not 0<args.degrees<=10:
        parser.error("First trials allow a positive 0..10 degree pan arc only")
    asyncio.run(trial(args.live,args.degrees))
