import sys, collections
from dataclasses import replace
from multiprocessing import Pool
from pennysim.skate import *
from pennysim.brain import *
from pennysim.rig import Kinematics
K=None
def worlds(n):
    r=np.random.default_rng(3); o=[SKATE]
    for _ in range(n-1): o.append(replace(SKATE,truck_stiffness=r.uniform(2.3,4.5),tip_friction=r.uniform(.5,1.),wheel_friction=r.uniform(.6,1.),rolling_coefficient=r.uniform(.01,.025),deck_top=r.uniform(.095,.105),board_mass=r.uniform(1.7,2.1)))
    return o
def skate(b,course,seed=0,kin=None,limit=70,params={},record=None):
    goal,cones,route=SKATE_COURSES[course]; r=Skater(replace(b,obstacles=cones),kin); rng=np.random.default_rng(seed)
    cone={r.m.geom(f'cone{i}').id:i for i in range(len(cones))}; hits=set()
    for _ in range(90): r.tick(carve_pose(0))
    br=Brain(r.k,((0,0),*route),cones,**{k:v for k,v in params.items() if k in KICK or k=='kick_below'})
    for k,v in params.items():
        if k.isupper(): setattr(br,k,v)
    r.trips=0; t0=r.d.time; vm=[]; tilt=0; gl=0; pts=[]
    while r.d.time-t0<limit and not (br.done and r.speed()<.05):
        p=r.pose()+rng.normal(0,[.005,.005,.01]); g,v=br.step(p,r.speed(),r.ref,r.d.time-t0); r.tick(g,vmax=np.array([v,2.,2.,2.,2.]))
        for c in r.d.contact[:r.d.ncon]:
            for a,q in (c.geom,c.geom[::-1]):
                if a in cone and q!=r.floor: hits.add(cone[a])
        vm.append(r.speed()); gl+=br.mode=='glide' and r.speed()>.05; tilt=max(tilt,r.tilt()); pts.append(r.pose()[:2])
        if record is not None: record.append(r.d.qpos.copy())
        if r.tilt()>.6: break
    err=np.array([np.hypot(*(br.path-p).T).min() for p in pts]); T=r.d.time-t0
    return dict(done=br.done,T=round(T,1),hits=len(hits),trips=r.trips,kicks=br.kicks,vmean=round(float(np.mean(vm)),2),vmax=round(max(vm),2),tilt=round(tilt,2),offroute=round(float(err.max()),2),glide=round(gl*.02/T,2),log=br.log)
def go(j):
    global K; K=K or Kinematics(); i,b,c,pa=j; return i,skate(b,c,i,K,params=pa)
if __name__=='__main__':
    ws=worlds(8); P=[dict(),dict(LOOK=.4),dict(LOOK=.75),dict(kick_below=.3),dict(kick_below=.18),dict(press=.010),dict(vpan=1.75)]
    with Pool(15) as p: R=p.map(go,[(i,b,'weave',q) for q in P for i,b in enumerate(ws)],chunksize=1)
    for n,q in enumerate(P):
        v=[x[1] for x in R[8*n:8*n+8]]; m=lambda k:np.median([x[k] for x in v])
        print('skate',q,'finished %d/8 hit-runs %d trip-runs %d | time %.0fs kicks %.0f speed mean %.2f max %.2f glide share %.0f%% off-route max %.2f tilt %.2f'%(sum(x['done'] for x in v),sum(x['hits']>0 for x in v),sum(x['trips']>0 for x in v),m('T'),m('kicks'),m('vmean'),max(x['vmax'] for x in v),100*m('glide'),max(x['offroute'] for x in v),max(x['tilt'] for x in v)))
    print('skate nominal',{k:v for k,v in R[0][1].items()})
