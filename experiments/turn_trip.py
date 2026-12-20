import sys
from multiprocessing import Pool
import numpy as np
from pennysim.primitives import *
from pennysim.rig import Kinematics
from experiments.calibrate import mounted
from experiments.search import worlds
K=None
def run(j):
    global K; K=K or Kinematics(); sp,pr,h,b=j
    rig=Rig(mounted(b),K); when=[]
    rig.on_frame=lambda r: when.append((r.s['trip']))
    kw=pivot_stroke(h); kw.update(speed=sp,press=pr); r=rig.stroke(**kw,coast=.3); n=when.index(True)/len(when) if True in when else -1
    return (sp,pr),r.trip,r.peak_lag,math.degrees(r.yaw),h,n
if __name__=='__main__':
    ws=worlds(8,5); import collections; T=collections.defaultdict(list)
    with Pool(14) as p:
        for k,*x in p.imap_unordered(run,[(s,q,h,b) for s in (.2,.35) for q in (.008,.014) for h in (-.12,-.09,-.07,-.045,.02,.045,.07,.09,.12) for b in ws],chunksize=4): T[k].append(x)
    for k,v in sorted(T.items()):
        a=np.array(v,float); print('speed,press',k,'trips',int(a[:,0].sum()),'/',len(a),'lag',a[:,1].max().round(3),'yaw/half sd',np.std(a[:,2]/a[:,3]).round(2),'trip halves',sorted(set(a[a[:,0]>0,3])),'at fraction',np.round(a[a[:,0]>0,4],2)[:8])
