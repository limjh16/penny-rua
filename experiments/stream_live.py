import sys
from skate_rua import *
from hebbian_rua import RuaClient
from penny_tools import PennyTools, JobMove, JobJointsGoal, JobGripper
from pennysim.skate import *
B=Path(os.environ['DIR'])/'board.json'; board=lambda: json.loads(B.read_text())
async def main():
    async with RuaClient(f"http://127.0.0.1:{os.environ['PORT']}") as c, c.session(record=False):
        t=PennyTools(c); await t.arm.enable()
        await t._run([JobMove(goal=JobJointsGoal(joints=[float(x) for x in carve_pose(0)]),max_joint_speed=1.0),JobGripper(gripper_opening=0.)],'ready'); K=KICK
        for lead,vp in ((.10,1.6),(.2,1.6),(.2,1.8),(.3,1.6)):
            try:
                async with t.arm.interactive_job() as job:
                    s=Stream(job,carve_pose(0),lead); dn,up=kick_poses(s.k); n=0; t0=time.time(); L=[]
                    async def go(goal,done,vmax=1.6,lim=4.):
                        a=time.time()
                        while not done() and time.time()-a<lim:
                            await s.tick(goal() if callable(goal) else goal,vmax); L.append((time.time()-t0,board()['fwd'],board()['yaw']))
                    g=up.copy(); g[0]=K['p0']-.3
                    await go(g,lambda: np.abs(s.ref-g).max()<.02)
                    def sweep():
                        q=(dn if K['td']<s.ref[0]<K['lo'] else up).copy(); q[0]=1.9; return q
                    a=board(); await go(sweep,lambda: s.ref[0]>1.6,np.array([vp,2.,2.,2.,2.])); tk=time.time()-t0
                    u=carve_pose(-1); b=board(); await go(u,lambda: False,lim=3.5); e=board()
                    L=np.array(L); i=L[:,1].argmax()
                    print(f"live lead {lead} vpan {vp}: updates {s.sent} peak {L[i,1]:.2f} m/s at {L[i,0]:.1f}s (kick done {tk:.1f}s) | carve left: yaw {math.degrees(e['yaw']-b['yaw']):+.0f} deg over {math.dist((b['x'],b['y']),(e['x'],e['y'])):.2f} m, speed left {e['fwd']:.2f}",flush=True)
                r=(await t.arm.state()); print('live   arm joints',np.round(r.commanded_joints or [],2),'wanted',np.round(s.ref,2),flush=True)
                await t._run([JobMove(goal=JobJointsGoal(joints=[float(x) for x in carve_pose(0)]),max_joint_speed=1.5)],'reset')
            except Exception as ex:
                st=await t.arm.state(); L=np.array(L); print('live peak so far',L[:,1].max().round(2)); print('live FAILED',repr(ex)[:200],'| mode',st.mode,'| fault',st.fault,'| last',str(st.last_command)[:900],'| t=%.2f ref'%(time.time()-t0),s.ref.round(2),'measured',np.round(st.measured_joints,2),flush=True); break
asyncio.run(main())
