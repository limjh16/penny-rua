import collections, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from pennysim.course import *
from pennysim.rig import Kinematics, Rig
from experiments.calibrate import mounted
from experiments.search import worlds
K=None
def random_course(r):
    cones=[]; tries=0
    while len(cones)<5:
        tries+=1
        if tries>200: cones,tries=[],0      # boxed in: start over
        c=(r.uniform(.8,2.1),r.uniform(-.9,.9),.05)
        if all(math.dist(c[:2],o[:2])>.75 for o in cones): cones.append(c)
    return (2.6,float(r.uniform(-.4,.4))),tuple(cones)
def run(j):
    global K; K=K or Kinematics(); i,b=j; r=np.random.default_rng(i)
    goal,cones=COURSES['slalom'] if i<20 else random_course(r)
    return i,drive(Rig(replace(mounted(b),obstacles=cones),K),goal,cones,r)
if __name__=='__main__':
    ws=worlds(60,5)
    with Pool(14) as p:
        out=[]
        for x in p.imap_unordered(run,list(enumerate(ws))): out.append(x); print("done",x[0],x[1]["end"],x[1]["steps"],x[1]["hits"],x[1]["trips"],flush=True)
    out.sort(key=lambda x:x[0])
    for name,sel in (('slalom',out[:20]),('random',out[20:])):
        rs=[r for _,r in sel]; clean=[r for r in rs if r['end']=='reached' and not r['hits'] and not r['trips']]
        print(name,len(rs),'ends',collections.Counter(r['end'] for r in rs),'hit a cone',sum(r['hits']>0 for r in rs),'tripped',sum(r['trips']>0 for r in rs),'CLEAN',len(clean),'median s',np.median([r['seconds'] for r in rs]),'steps',np.median([r['steps'] for r in rs]))
    for i,r in out:
        if r['end']!='reached' or r['hits'] or r['trips']: print(i,{k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items() if k not in ('tools','lags')})
    print('trips by tool',collections.Counter(t for _,r in out for t in r['trip_tools']), 'calls by tool',collections.Counter(a for _,r in out for a,_ in r['tools']))
    print('worst lag by tool',{k:round(max(l for _,r in out for a,l in r['lags'] if a==k),3) for k in ('turn','kick','nudge')})
