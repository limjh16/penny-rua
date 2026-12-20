from multiprocessing import Pool
from dataclasses import replace
from pennysim.skate import *
from pennysim.flow import *
from pennysim.rig import Kinematics
from experiments.sidekick import roll
K=None
def run(j):
    global K; K=K or Kinematics(); s,u,ks,mu,rr,ps=j; po=kick_poses(K,deck=FLOW.deck_top,**{k:PUSH[k] for k in('reach','press','lean','hover')})
    r=Skater(replace(FLOW,truck_stiffness=ks,tip_friction=mu,rolling_coefficient=rr),K); g=np.array([ps*1.57,*(TUCK+(OUT-TUCK)*abs(ps))])
    ready(r)
    for _ in range(110): r.tick(g, 1.5)
    roll(r,UNTIL); a=r.pose(); S=Stroke(po,s,u); tr=[]; vm=0; tg=None; t0=r.d.time
    while True:
        g,l,f=S.step(r.ref,r.speed())
        if f: break
        r.tick(g,l); p=r.pose(); c,q=math.cos(a[2]),math.sin(a[2]); d=p-a; tr.append((c*d[0]+q*d[1],-q*d[0]+c*d[1],wrap(d[2]))); vm=max(vm,r.speed())
        if S.phase=='glide' and tg is None: tg=len(tr)-1
    if r.trips or r.scrapes: raise ValueError((j, r.trips, r.scrapes))
    tr=np.array(tr); n=len(tr); idx=[int(n*k/7) for k in range(1,7)]+[n-1]
    return (ps,s,u),tr[idx],(tr[-1][0],tr[-1][1],math.degrees(tr[-1][2]),vm,r.d.time-t0,math.hypot(*(tr[-1]-tr[tg])[:2]),r.trips,r.scrapes,(n-tg)*.02),np.minimum(r.guard.minimum,r.command_guard.minimum)
if __name__=='__main__':
    W=[(2.,.8,.015),(1.7,.6,.012),(2.7,.9,.02)]
    with Pool(4) as p: R=p.map(run,[(s,u,*w,ps) for s,u in OPTIONS for w in W for ps in(-1,0,1)],chunksize=1)
    print("Minimum clearance bounds (m), OAK / River / adapter",np.min([x[3] for x in R],axis=0))
    T={}
    for q in (-1,0,1):
        for o in OPTIONS:
            v=[x for x in R if x[0]==(q,*o)]; T[f'{q},{o[0]},{o[1]}']=v[0][1].round(4).tolist(); a=np.array([x[2] for x in v])
            print('flow arm was %+d, kick %s carve %+.1f: fwd %.2f (%.2f..%.2f) side %+.2f yaw %+.0f (%+.0f..%+.0f) peak %.2f | glide %.2f m %.1fs, cycle %.1fs trips %d scrapes %d'%(q,'R' if o[0]>0 else 'L',o[1],a[0,0],a[:,0].min(),a[:,0].max(),a[0,1],a[0,2],a[:,2].min(),a[:,2].max(),a[:,3].mean(),a[:,5].mean(),a[:,8].mean(),a[:,4].mean(),a[:,6].sum(),a[:,7].sum()))
    TABLE.write_text(json.dumps(T, indent=1) + "\n")
