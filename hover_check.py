import argparse
import asyncio
import json
import time
from pathlib import Path
import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ArmMode, JobMove, JobJointsGoal, JobRunCompleted
from pennysim.rig import Kinematics
from pennysim.board import build
from pennysim.flow import FLOW
from pennysim.clearance import Sweep


async def run(live):
    records=[]
    async with RuaClient("http://127.0.0.1:8792") as client:
        state=await client.state()
        if state.robot!="so101-5B90101464":
            raise RuntimeError("Wrong robot")
        arm=client.arm("arm")
        s=await arm.state()
        if s.mode!=ArmMode.holding or s.fault or s.active_trip or s.active_command or s.interlocks:
            raise RuntimeError("Expected idle healthy hold")
        q0=np.array(s.measured_joints)
        k=Kinematics()
        p,rot=k.fk(q0)
        if np.linalg.norm(p-np.array(s.tool.position))>.001:
            raise RuntimeError("Offline and server tool frames disagree")
        radial=p[:2]-np.array([.0388,0.])
        radial/=np.linalg.norm(radial)
        lean=float(np.arctan2(rot[:2,2]@radial,-rot[2,2]))
        target=p+np.array([0.,0.,.005])
        q1,error=k.ik(target,lean,q0,float(q0[4]))
        if error>.0005 or np.max(abs(q1-q0))>.10:
            raise RuntimeError("Unexpected hover IK result")
        guard=Sweep(build(FLOW))
        guard.check([*q0,0.])
        guard.check([*q1,0.])
        guard.check([*q0,0.])
        print(json.dumps(dict(live=live,initial_joints=q0.tolist(),raised_joints=q1.tolist(),
             initial_tool_m=p.tolist(),raised_tool_m=k.fk(q1)[0].tolist(),
             clearance_mm=(guard.minimum*1000).tolist())),flush=True)
        if not live:
            return
        if await client.get_session() is not None:
            raise RuntimeError("Another session appeared; no motion sent")
        async with client.session(client="penny-pivot-hover-check",record=False):
            for name,goal in (("raise_5mm",q1),("return",q0)):
                fresh=await arm.state()
                if fresh.mode!=ArmMode.holding or fresh.fault or fresh.active_trip or fresh.active_command:
                    raise RuntimeError("Hold changed; no next motion")
                expected=q0 if name=="raise_5mm" else q1
                if np.max(abs(np.array(fresh.measured_joints)-expected))>.025:
                    raise RuntimeError("Pose changed before motion")
                job=await arm.start_job([JobMove(goal=JobJointsGoal(joints=goal.tolist()),
                    max_joint_speed=.10,at_seconds=2.)],expected_revision=fresh.revision,
                    purpose="Supervised pivot investigation: "+name)
                try:
                    result=await asyncio.wait_for(job.wait(),timeout=12.)
                    after=await arm.state()
                    record=dict(phase=name,utc_s=time.time(),outcome=str(result.phase),
                        state=after.model_dump(mode="json"))
                    records.append(record)
                    print(json.dumps(record,default=str),flush=True)
                    if not isinstance(result.phase,JobRunCompleted) or after.fault or after.active_trip:
                        raise RuntimeError("Hover move did not complete cleanly")
                    if np.max(abs(np.array(after.measured_joints)-goal))>.025:
                        raise RuntimeError("Hover feedback differs from target")
                    await asyncio.sleep(.5)
                except BaseException:
                    await job.cancel()
                    raise
    Path("results/physical-hover-check.json").write_text(json.dumps(records,indent=2,default=str)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true")
    asyncio.run(run(p.parse_args().live))
