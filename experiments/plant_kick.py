"""Kick on either side from a tucked start, arm base square in the middle of the board."""
from experiments.sidekick import floor_force, wheels_down, roll
from multiprocessing import Pool
from dataclasses import replace
from pennysim.skate import *
from pennysim.rig import Kinematics
K=None; TUCK=np.array([0.,-1.0,1.3,.5,0.])
def run(j):
    global K; K=K or Kinematics(); ci,c,side,v0,ks,mu,bal=j; reach,press,lean,h0,p0,td,lo,vp=c
    b=Board(arm_x=0.,truck_stiffness=ks,tip_friction=mu,ballast_mass=bal,ballast_x=-.17)
    dn,up=kick_poses(K,reach=reach,press=press,lean=lean,hover=.03); _,hi=kick_poses(K,reach=reach,press=press,lean=lean,hover=h0)
    r=Skater(b,K); s=TUCK.copy(); s[0]=side*1.2
    for _ in range(110): r.tick(s)
    if v0: roll(r,v0)
    r.trips=r.scrapes=0; a=r.pose(); t0=r.d.time; L=[]; V=np.array([1.8,2.2,2.2,2.2,2.2])
    g=hi.copy(); g[0]=side*p0; n=0
    while np.abs(r.ref-g).max()>.08 and n<150: r.tick(g,V); n+=1
    g=dn.copy(); g[0]=side*p0; n=0
    while np.abs(r.ref-g).max()>.04 and n<60: r.tick(g,V); n+=1
    tw=r.d.time-t0; n=0; V[0]=vp; td=0
    while side*r.ref[0]<lo+.25 and n<150:
        p=side*r.ref[0]; g=(dn if td<p<lo else up).copy(); g[0]=side*1.9; r.tick(g,V); n+=1; L.append((floor_force(r),wheels_down(r)))
    v=r.speed(); y=r.pose()[2]; s=TUCK.copy(); s[0]=side*1.57; T=r.d.time-t0
    for _ in range(50): r.tick(s,np.array([1.6,2,2,2,2]))
    L=np.array(L); return ci,side,(v,side*math.degrees(y-a[2]),r.trips+r.scrapes,tw,T,L[:,0].max(),(L[:,1]<4).mean(),r.speed(),math.degrees(r.pose()[2]-y)*side)
if __name__=='__main__':
    rg=np.random.default_rng(5); C=[]
    for _ in range(420):
        p0=rg.uniform(.35,.9); C.append((rg.uniform(.28,.41),rg.uniform(.0,.035),rg.uniform(-.1,.5),rg.uniform(.025,.05),p0,p0+rg.uniform(.0,.5),rg.uniform(1.2,1.65),rg.uniform(1.3,2.3)))
    import sys; B=float(sys.argv[1])
    with Pool(15) as p:
        def ev(ids,conds):
            D={}
            for ci,s,o in p.imap_unordered(run,[(i,C[i],*c) for i in ids for c in conds],chunksize=4): D.setdefault(ci,[]).append(o)
            return D
        sc=lambda a:a[:,7].min()*.5+a[:,7].mean()*.5-.02*min(a[:,2].sum(),10)-.006*np.abs(a[:,1]).max()-.03*a[:,4].mean()
        D=ev(range(420),[(1,0.,3.,.8,B),(-1,.15,3.,.6,B)]); top=sorted(D,key=lambda i:-sc(np.array(D[i])))[:16]
        D=ev(top,[(s,v,k,m,B) for s in(1,-1) for v in(0.,.2) for k,m in((3.,.8),(2.3,.6),(4.5,.5),(3.,1.))])
    for i in sorted(D,key=lambda i:-sc(np.array(D[i])))[:5]:
        a=np.array(D[i]); print('plant ballast',B,'speed %.2f..%.2f yaw(toward kick side=-) %+.0f..%+.0f trips %d windup %.1fs total %.1fs F %.0fN wheels-light %.0f%% | 1 s later, arm tucked: v %.2f..%.2f yaw %+.0f'%(a[:,0].min(),a[:,0].max(),a[:,1].min(),a[:,1].max(),a[:,2].sum(),a[:,3].mean(),a[:,4].mean(),a[:,5].max(),100*a[:,6].mean(),a[:,7].min(),a[:,7].max(),a[:,8].mean()),dict(zip(('reach','press','lean','h0','p0','td','lo','vpan'),np.round(C[i],3).tolist())))
