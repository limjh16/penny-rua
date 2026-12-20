"""Find strokes that work over a range of unknowns, not just at the nominal guesses."""
import json, os, sys, time
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from pennysim.rig import Board, Kinematics, Rig
K=None
def worlds(n, seed=1):
    r=np.random.default_rng(seed); out=[Board()]
    for _ in range(n-1):
        out.append(Board(tip_friction=r.uniform(.5,1.0), wheel_friction=r.uniform(.5,1.0), rolling_coefficient=r.uniform(.008,.04),
            truck_stiffness=r.uniform(8,50), deck_top=r.uniform(.09,.11), ballast_mass=r.uniform(0,1.0), board_mass=r.uniform(1.6,2.2)))
    return out
def cand(kind, r):
    sp=r.uniform(.15,.6); pr=r.uniform(.004,.02)
    if kind=='forward':  a,b=r.uniform(.28,.36),r.uniform(.18,.24); return dict(start=(a,0),end=(b,0),press=pr,speed=sp,lean=(r.uniform(.1,.6),r.uniform(-.1,.4)))
    if kind=='back':     a,b=r.uniform(.18,.24),r.uniform(.28,.36); return dict(start=(a,0),end=(b,0),press=pr,speed=sp,lean=(r.uniform(-.1,.4),r.uniform(.1,.6)))
    if kind=='kick':     y=r.uniform(.14,.26); return dict(start=(r.uniform(.08,.24),y),end=(r.uniform(-.12,.02),y),press=pr,speed=sp,lean=(r.uniform(0,.4),)*2)
    if kind=='pivot':    x=r.uniform(.2,.34); h=r.uniform(.04,.14); return dict(start=(x,-h),end=(x,h),press=pr,speed=sp,lean=(r.uniform(0,.5),)*2)
def run(job):
    global K
    K=K or Kinematics()
    i,j,b,kw=job
    try: rep=Rig(b,K).stroke(**kw,coast=.8)
    except Exception as e: return i,j,None
    return i,j,(rep.dx,rep.dy,rep.yaw,rep.trip,rep.fell,rep.max_tilt,rep.peak_lag,rep.ik_error,rep.seconds,rep.peak_load)
if __name__=='__main__':
    t=time.time(); r=np.random.default_rng(0); final={}
    with Pool(int(os.environ.get('W',10))) as p:
        for kind in ('forward','back','kick','pivot'):
            cs=[cand(kind,r) for _ in range(110)]
            def score(ws, cs, seeds):
                tab={}
                for i,j,x in p.imap_unordered(run,[(i,j,b,c) for i,c in enumerate(cs) for j,b in enumerate(ws)],chunksize=8): tab.setdefault(i,[]).append(x)
                res=[]
                for i,xs in tab.items():
                    if any(x is None for x in xs): continue
                    a=np.array(xs,float); good=(a[:,3]==0)&(a[:,4]==0)&(a[:,7]<.004)
                    sign={'forward':1,'back':-1,'kick':1,'pivot':-1}[kind]
                    m=sign*a[:,2 if kind=='pivot' else 0]
                    res.append((good.mean()*np.percentile(m*good,20),good.mean(),i,a,m))
                return sorted(res,key=lambda x:-x[0])
            top=score(worlds(4),cs,0)[:8]
            fine=score(worlds(24,7),[cs[x[2]] for x in top],0)
            print(f'\n== {kind}  ({time.time()-t:.0f}s)')
            for s,g,i,a,m in fine[:3]:
                c=cs[top[i][2]]
                print(f' no-trip {g:.0%}  progress p10/med/p90 {np.round(np.percentile(m,[10,50,90]),3)}  yaw med {np.median(a[:,2]):+.3f} sd {a[:,2].std():.3f}  dx {np.median(a[:,0]):+.3f} dy {np.median(a[:,1]):+.3f} tilt {a[:,5].max():.2f} lag p90 {np.percentile(a[:,6],90):.3f} T {np.median(a[:,8]):.1f}s', {k:np.round(v,3).tolist() for k,v in c.items()})
            b=fine[0]; final[kind]={k:np.round(v,4).tolist() for k,v in cs[top[b[2]][2]].items()}
    json.dump(final,open('results/strokes.json','w'),indent=1)
