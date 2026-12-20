import json
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from pennysim.primitives import *
from pennysim.rig import Kinematics
from experiments.search import worlds
K=None
F=dict(nudge=nudge_stroke,kick=kick_stroke,pivot=pivot_stroke)
def mounted(b): return replace(b,arm_x=MOUNT.arm_x,arm_yaw=MOUNT.arm_yaw,ballast_x=.15)
def run(j):
    global K; K=K or Kinematics(); kind,v,b=j
    r=Rig(mounted(b),K).stroke(**F[kind](v),coast=2.5 if kind=='kick' else .5)
    return kind,v,(r.dx,r.dy,r.yaw,r.trip,r.fell,r.peak_lag,r.seconds,r.max_tilt,r.peak_load,r.slip)
if __name__=='__main__':
    ws=worlds(20,11); V=dict(nudge=[.03,.06,.09,.12,.14],kick=[.2,.3,.4,.5,.6,.7],pivot=[-.14,-.10,-.06,-.03,.03,.06,.10,.14])
    with Pool(12) as p: out=p.map(run,[(k,v,b) for k in V for v in V[k] for b in ws],chunksize=4)
    tab={}; res=dict(nudge_in=[0.],nudge_dx=[0.],kick_in=[],kick_dx=[],pivot_in=[0.],pivot_yaw=[0.],pivot_dx=[0.],pivot_dy=[0.])
    for k,v,x in out: tab.setdefault((k,v),[]).append(x)
    for (k,v),xs in tab.items():
        a=np.array(xs,float); m=np.median(a,0)
        print(k,v,'dx %.3f (sd %.3f, %.3f..%.3f) dy %.3f yaw %.1f deg (sd %.1f) trips %d/20 falls %d lag %.3f load %.2f slip %.3f T %.1f'%(m[0],a[:,0].std(),a[:,0].min(),a[:,0].max(),m[1],np.degrees(m[2]),np.degrees(a[:,2].std()),a[:,3].sum(),a[:,4].sum(),a[:,5].max(),a[:,8].max(),np.nanmax(a[:,9]) if k!='kick' else -1,m[6]))
        res[k+'_in'].append(v)
        if k=='pivot':
            for n,z in zip(('yaw','dx','dy'),(m[2],m[0],m[1])): res['pivot_'+n].append(float(z))
        else: res[k+'_dx'].append(float(m[0]))
    CAL.write_text(json.dumps(res,indent=1))
