from experiments.sidekick import *
K=None
def go(j):
    global K; K=K or Kinematics(); ks,ang,lift=j
    r=Skater(Board(arm_x=0.,arm_yaw=-.5,truck_stiffness=ks),K); g=[max(math.radians(ang)-.5,-1.9),1.0-lift,-.9,.1,0.]
    for _ in range(130): r.tick(g)
    roll(r,.5)
    for _ in range(25): r.tick(g)
    a=r.pose(); s=0
    for _ in range(40): r.tick(g); s+=r.speed()*.02
    return j,math.degrees(r.lean_angle()),(r.pose()[2]-a[2])/s,r.d.site_xpos[r.tip][2]
if __name__=='__main__':
    with Pool(15) as p:
        for j,l,k,z in p.map(go,[(k,a,l) for k in(2.,3.,4.,6.) for l in (0.,.3) for a in(-90,-45,0,45,90)]): print('carve spring %.0f lift %.1f arm %+d deg: lean %+.1f deg, curvature %+.2f /m, radius %.1f m, tip height %.2f'%(j[0],j[2],j[1],l,k,1/abs(k) if abs(k)>.01 else 99,z))
