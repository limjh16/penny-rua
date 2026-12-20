"""Push one assumption at a time until the course fails. 8 noisy runs per setting."""
import collections, math
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from pennysim.course import *
from pennysim.primitives import MOUNT
from pennysim.rig import Kinematics, Rig
K=None; N=6
CASES={'baseline':{}, 'tip grip 0.3':dict(tip_friction=.3),'tip grip 0.2':dict(tip_friction=.2),'wheel drag 0.06':dict(rolling_coefficient=.06),'wheel drag 0.10':dict(rolling_coefficient=.10),
 'deck 15mm lower than told':dict(deck_top=.085,told=.10),'deck 15mm higher than told':dict(deck_top=.115,told=.10),'weak motors 1.9Nm':dict(torque_limit=1.9),'weak motors 1.2Nm':dict(torque_limit=1.2),
 '+1kg on board':dict(ballast_mass=1.,ballast_x=.15),'+2kg on board':dict(ballast_mass=2.,ballast_x=.15),'board 1.0kg':dict(board_mass=1.0),'camera noise 3cm 5deg':dict(noise=(.03,.087)),'very loose trucks':dict(truck_stiffness=4.)}
def run(j):
    global K; K=K or Kinematics(); name,i=j; kw=dict(CASES[name]); noise=kw.pop('noise',(.01,.02)); told=kw.pop('told',None)
    goal,cones=COURSES['slalom']; rig=Rig(replace(MOUNT,obstacles=cones,**kw),K)
    if told: rig.floor_z=lambda: -told
    r=drive(rig,goal,cones,np.random.default_rng(i),noise=noise,steps=35); return name,r
if __name__=='__main__':
    T=collections.defaultdict(list)
    with Pool(14) as p:
        for k,r in p.imap_unordered(run,[(k,i) for k in CASES for i in range(N)]): T[k].append(r)
    for k in CASES:
        v=T[k]; print(f"{k:28s} reached {sum(r['end']=='reached' for r in v)}/{N}  cones hit {sum(r['hits']>0 for r in v)}  runs with trips {sum(r['trips']>0 for r in v)}  strokes {np.median([r['steps'] for r in v]):.0f}  dist {np.median([r['distance'] for r in v]):.2f}",flush=True)
