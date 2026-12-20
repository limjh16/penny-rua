"""Kick with vertical compliance: hold a light floor force by adjusting finger height; sweep stiffly."""
from experiments.sidekick import floor_force, wheels_down, roll
from multiprocessing import Pool
from pennysim.skate import *
from pennysim.rig import Kinematics
K=None; TUCK=np.array([0.,-1.0,1.3,.5,0.]); H=np.linspace(-.05,.11,17)
def ladder(k,reach,lean):
    """Shoulder/elbow/wrist for the fingertips at each height above the (level) floor."""
    P=[]; q=None
    for h in H[::-1]:
        z=-.10+h
        if q is None: q=min((k.ik([.0388+reach,0,z],lean,[0,a,b,w,0],0.) for a in(-.6,0.,.6) for b in(-.6,.2,1.) for w in(.3,1.,1.5)),key=lambda r:r[1])[0]
        q,e=k.ik([.0388+reach,0,z],lean,q,0.); P.append((q,e))
    P=P[::-1]; return np.array([p[0] for p in P]),max(p[1] for p in P)
def at(T,h): return np.array([np.interp(h,H,T[:,i]) for i in range(5)])
def run(j):
    global K; K=K or Kinematics(); ci,c,side,v0,ks,mu=j; reach,lean,h0,p0,td,lo,vp,Ft,kz,mount=c
    T,e=ladder(K,reach,lean)
    if e>.006: return ci,side,None
    r=Skater(Board(arm_x=0.,truck_stiffness=ks,tip_friction=mu,arm_yaw=-mount),K); s=TUCK.copy(); s[0]=side*1.2-mount
    for _ in range(110): r.tick(s)
    if v0: roll(r,v0)
    r.trips=0; a=r.pose(); t0=r.d.time; L=[]; V=np.array([2.,2.5,2.5,2.5,2.5]); g=at(T,h0); g[0]=side*p0-mount; n=0
    while np.abs(r.ref-g).max()>.1 and n<150: r.tick(g,V); n+=1
    tw=r.d.time-t0; n=0; V[0]=vp; h=h0; Fs=[0.]*3; end=side*1.9 if not mount else (1.9 if side>0 else -1.9)
    while side*(r.ref[0]+mount)<lo+.2 and n<150:
        p=side*(r.ref[0]+mount)
        if p<td: h=h0
        elif p<lo:
            if h>.012 and Fs[-2]<.3: h-=.30*.02               # come down at 0.3 m/s until touch
            else: h+=np.clip(kz*(Fs[-2]-Ft),-.5,.5)*.02         # then give way above the target force
        else: h+=.5*.02
        h=float(np.clip(h,-.05,.11)); g=at(T,h); g[0]=end; r.tick(g,V); n+=1; Fs.append(floor_force(r)); L.append((Fs[-1],wheels_down(r)))
    v=r.speed(); y=r.pose()[2]; s=TUCK.copy(); s[0]=side*1.4-mount; tt=r.d.time-t0
    for _ in range(50): r.tick(s,np.array([1.4,2,2,2,2]))
    L=np.array(L); return ci,side,(v,side*math.degrees(y-a[2]),r.trips,tw,tt,L[:,0].max(),(L[:,1]<4).mean(),r.speed(),math.degrees(r.pose()[2]-y)*side)
if __name__=='__main__':
    rg=np.random.default_rng(6); C=[]
    for _ in range(420):
        p0=rg.uniform(.1,.75); C.append((rg.uniform(.28,.40),rg.uniform(-.1,.5),rg.uniform(.02,.08),p0,p0+rg.uniform(.0,.5),rg.uniform(1.1,1.6),rg.uniform(1.4,2.4),rg.uniform(3,12),rg.uniform(.005,.08),0.))
    with Pool(15) as p:
        def ev(ids,conds):
            D={}
            for ci,s,o in p.imap_unordered(run,[(i,C[i],*c) for i in ids for c in conds],chunksize=4):
                if o: D.setdefault(ci,[]).append(o)
            return D
        sc=lambda a:a[:,7].min()*.5+a[:,7].mean()*.5-.3*(a[:,2].sum()>0)-.004*np.abs(a[:,1]).max()
        D=ev(range(len(C)),[(1,0.,3.,.8),(-1,.2,3.,.6)]); top=sorted(D,key=lambda i:-sc(np.array(D[i])))[:16]
        D=ev(top,[(s,v,k,m) for s in(1,-1) for v in(0.,.25) for k,m in((3.,.8),(2.3,.6),(4.5,.5),(3.,1.))])
    for i in sorted(D,key=lambda i:-sc(np.array(D[i])))[:6]:
        a=np.array(D[i]); print('kick3 speed %.2f..%.2f yaw %+.0f..%+.0f trips %d windup %.1fs total %.1fs peakF %.0fN wheels-light %.0f%% | 1 s later tucked: v %.2f..%.2f mean %.2f yaw %+.0f'%(a[:,0].min(),a[:,0].max(),a[:,1].min(),a[:,1].max(),a[:,2].sum(),a[:,3].mean(),a[:,4].mean(),a[:,5].max(),100*a[:,6].mean(),a[:,7].min(),a[:,7].max(),a[:,7].mean(),a[:,8].mean()),dict(zip(('reach','lean','h0','p0','td','lo','vpan','Ft','kz'),np.round(C[i],3).tolist())))
