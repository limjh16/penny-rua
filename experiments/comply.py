"""Does softening only the vertical joints (shoulder lift, elbow, wrist) keep the wheels down during a kick?"""
from experiments.sidekick import *
K=None
C=[(.279,.027,-.09,.021,-.19,.40,1.19,1.9,1.74,.6),(.324,.016,.36,.032,-.05,.24,1.19,1.9,1.61,.4),(.313,.028,.45,.035,.19,.22,1.32,1.9,1.59,.4)]
def go(j):
    global K; K=K or Kinematics(); ci,soft,dp,ks,mu,v0=j; reach,press,lean,hover,p0,td,lo,p1,vp,yaw=C[ci]
    (dn,e1),(up,e2)=poses(K,reach,press+dp,lean,hover)
    if max(e1,e2)>.005: return j[:3],None
    r=Skater(Board(arm_x=0.,arm_yaw=-yaw,truck_stiffness=ks,tip_friction=mu),K)
    for a in r.act[1:4]: r.m.actuator_gainprm[a,0]*=soft; r.m.actuator_biasprm[a,1]*=soft
    s=up.copy(); s[0]=p0
    for _ in range(90): r.tick(s)
    if v0: roll(r,v0)
    r.trips=0; a=r.pose(); st=[]; kick(r,dn,up,1,td,lo,p1,vp,stat=st); st=np.array(st); on=st[st[:,0]>.5]
    return j[:3],(r.speed(),math.degrees(r.pose()[2]-a[2]),r.trips,st[:,0].max(),(st[:,1]<4).mean(),on[:,0].std()/max(on[:,0].mean(),.1) if len(on) else 0)
if __name__=='__main__':
    import collections; T=collections.defaultdict(list)
    J=[(c,s,dp,k,m,v) for c in range(3) for s in (1.,.5,.25) for dp in (-.008,0.,.01,.02) for k,m in((3.,.8),(6.,.5)) for v in(0.,.3)]
    with Pool(15) as p:
        for k,o in p.imap_unordered(go,J,chunksize=3):
            if o: T[k].append(o)
    for k,v in sorted(T.items()):
        a=np.array(v); print('kick#%d vertical stiffness x%.2f extra press %+.0f mm: speed %.2f..%.2f yaw %+.0f..%+.0f trips %d peak %.0fN wheels-light %.0f%%'%(k[0],k[1],k[2]*1000,a[:,0].min(),a[:,0].max(),a[:,1].min(),a[:,1].max(),a[:,2].sum(),a[:,3].max(),100*a[:,4].mean()))
