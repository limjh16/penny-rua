"""Skater's push: sweep the arm round the side with the base joint, touch down already moving."""
import sys
from multiprocessing import Pool
from dataclasses import replace
from pennysim.skate import *
from pennysim.rig import Kinematics
K=None
def poses(k,reach,press,lean,hover,deck=.10):
    c=lambda z:min((k.ik([.0388+reach,0,z],lean,[0,a,b,w,0],0.) for a in(-.6,0.,.6) for b in(-.6,.2,1.) for w in(.3,1.,1.5)),key=lambda r:r[1])
    return c(-deck-press),c(-deck+hover)
def floor_force(r):
    F=0.
    for i in range(r.d.ncon):
        c=r.d.contact[i]; gs=set(map(int,c.geom))
        if r.floor in gs and not gs&r.wheels: f=np.zeros(6); mujoco.mj_contactForce(r.m,r.d,i,f); F+=f[0]
    return F
def wheels_down(r):
    on=set()
    for c in r.d.contact[:r.d.ncon]:
        if r.floor in c.geom: on|=r.wheels&set(map(int,c.geom))
    return len(on)
def kick(r,down,up,side,td,lo,p1,vpan=2.5,stat=None):
    """side +1: sweep on the right. Fingers are told down at pan td and up at pan lo."""
    n=0
    while abs(side*p1-r.ref[0])>.03 and n<150:
        p=side*r.ref[0]; g=(down if td<p<lo else up).copy(); g[0]=side*p1; r.tick(g,vmax=np.array([vpan,2.5,2.5,2.5,2.5])); n+=1
        if stat is not None: stat.append((floor_force(r),wheels_down(r)))
def roll(r,v0):
    y=r.pose()[2]; r.d.qvel[0]+=v0*math.cos(y); r.d.qvel[1]+=v0*math.sin(y)
    for w in('front_l','front_r','rear_l','rear_r'): r.d.qvel[r.m.joint('wheel_'+w).dofadr[0]]=v0/.0295
def run(j):
    global K; K=K or Kinematics(); v0,ks,mu,reach,press,lean,hover,p0,td,lo,p1,vpan,yaw=j
    (dn,e1),(up,e2)=poses(K,reach,press,lean,hover)
    if max(e1,e2)>.005: return j,None
    r=Skater(Board(arm_x=0.,arm_yaw=-yaw,truck_stiffness=ks,tip_friction=mu),K); s=up.copy(); s[0]=p0
    for _ in range(90): r.tick(s)
    if v0: roll(r,v0)
    r.trips=0; r.maxlag=0; a=r.pose(); st=[]; kick(r,dn,up,1,td,lo,p1,vpan,stat=st); v=r.speed(); y1=r.pose()[2]; st=np.array(st)
    return j,(v,math.degrees(y1-a[2]),r.trips,r.tilt(),r.maxlag,st[:,0].max(),(st[:,1]<4).mean())
if __name__=='__main__':
    rg=np.random.default_rng(1); J=[]
    for _ in range(400):
        yaw=float(rg.choice([.4,.6])); vp=rg.uniform(1.5,2.5); lo=rg.uniform(1.0,1.5)+.0; td=lo-rg.uniform(.6,1.4); p0=max(td-rg.uniform(.0,.9),-.9)
        c=(rg.uniform(.2,.34),rg.uniform(.0,.035),rg.uniform(-.1,.5),rg.uniform(.015,.045),p0,td,lo,1.9,vp,yaw)
        J+=[(v,ks,mu,*c) for v,ks,mu in((0.,4.,.8),(.35,4.,.8),(.35,8.,.5))]
    with Pool(15) as p: R=dict(x for x in p.imap_unordered(run,J,chunksize=8))
    T=[]
    for c in {j[3:] for j in J}:
        o=[R[(v,ks,mu,*c)] for v,ks,mu in((0.,4.,.8),(.35,4.,.8),(.35,8.,.5))]
        if None in o: continue
        T.append((min(o[0][0],o[1][0]-.2,o[2][0]-.2)-.3*(sum(x[2] for x in o)>0),o,c))
    T.sort(key=lambda t:-t[0]); print('kick candidates',len(T),'without trips',sum(sum(x[2] for x in t[1])==0 for t in T))
    for s,o,c in T[:8]:
        print('kick score %.2f |'%s,' | '.join('v %.2f yaw %+.0f trip %d tilt %.2f F %.0fN lifted %.0f%%'%(x[0],x[1],x[2],x[3],x[5],100*x[6]) for x in o)); print('kick    reach %.3f press %.3f lean %.2f hover %.3f p0 %.2f td %.2f lo %.2f p1 %.2f vpan %.2f mount %.1f'%c)
