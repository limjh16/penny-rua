"""Kick and carve through the real RUA server."""
import asyncio, json, math, os, time
from pathlib import Path
import numpy as np
from hebbian_rua import RuaClient
from penny_tools import *
from pennysim.skate import *
B=Path(os.environ['DIR'])/'board.json'; board=lambda: json.loads(B.read_text())
def mv(q,**k): return JobMove(goal=JobJointsGoal(joints=[float(x) for x in q]),**k)
def wp(q,**k): return JobWaypoint(at=JobJointsGoal(joints=[float(x) for x in q]),**k)
def at(q,p): q=np.array(q); q[0]=p; return q
async def watch(task):
    S=[]
    while not task.done():
        b=board(); S.append((b['t'],b['fwd'],b['yaw'],b['x'],b['y'])); await asyncio.sleep(.02)
    return np.array(S)
async def main():
    async with RuaClient(f"http://127.0.0.1:{os.environ['PORT']}") as c, c.session(record=False):
        t=PennyTools(c); r=await t.arm.enable(); print('live enable',r.completed)
        print('live start',await t._run([mv(carve_pose(0),max_joint_speed=1.0),JobGripper(gripper_opening=0.)],'ready'))
        for name,vm,da,db in (('A',1.6,.25,.25),('B',2.0,.25,.25),('C',2.4,.3,.3),('D',2.0,.45,.45)):
            dn,up=kick_poses(t.k); K=KICK
            steps=[mv(at(up,K['p0']-.3),max_joint_speed=2.0),
                   mv(at(up,1.9),waypoints=[wp(at(up,K['td']-.15)),wp(at(dn,K['td']-.15+da)),wp(at(dn,K['lo'])),wp(at(up,K['lo']+db))],max_joint_speed=vm),
                   mv(carve_pose(0),max_joint_speed=2.0)]
            b0=board(); task=asyncio.create_task(t._run(steps,'Kick')); S=await watch(task)
            try: res=task.result()
            except Exception as e: res=repr(e)[:500]
            i=S[:,1].argmax(); print(f"live kick {name} vmax {vm}: peak {S[i,1]:.2f} m/s at {S[i,0]-S[0,0]:.1f}s, yaw {math.degrees(S[-1,2]-S[0,2]):+.0f}, job {S[-1,0]-S[0,0]:.1f}s end speed {S[-1,1]:.2f} dist {math.dist(S[0,3:],S[-1,3:]):.2f}",res,flush=True)
            if not(isinstance(res,dict) and res['ok']): await t.arm.enable(); continue
            u=-1 if name in 'AC' else 1
            task=asyncio.create_task(t._run([mv(carve_pose(u),max_joint_speed=2.0)],'Carve')); S=await watch(task); await asyncio.sleep(3); b=board()
            print(f"live   carve {u:+d}: job {S[-1,0]-S[0,0]:.1f}s, total yaw {math.degrees(b['yaw']-S[0,2]):+.0f} deg while rolling {math.dist(S[0,3:],(b['x'],b['y'])):.2f} m",task.result(),flush=True)
asyncio.run(main())
