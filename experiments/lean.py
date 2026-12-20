"""How tightly can the board carve when the arm just hangs its weight out to one side?"""
import sys
from dataclasses import replace
from multiprocessing import Pool
from pennysim.skate import *
K=None
def run(j):
    from pennysim.rig import Kinematics
    global K; K=K or Kinematics(); ks,wm,side=j
    r=Skater(Board(arm_x=0.0,arm_yaw=0.,truck_stiffness=ks,wrist_mass=wm),K)
    out=[math.copysign(math.pi/2,side),1.0,-.9,0.1,0.]       # stretched out level
    for _ in range(120): r.tick(out)
    reach=r.d.site_xpos[r.tip]-r.d.qpos[:3]
    y=r.pose()[2]; r.d.qvel[0]+=.5*math.cos(y); r.d.qvel[1]+=.5*math.sin(y)
    for w in('front_l','front_r','rear_l','rear_r'): r.d.qvel[r.m.joint('wheel_'+w).dofadr[0]]=.5/.0295
    for _ in range(25): r.tick(out)
    p0,v0,s=r.pose(),r.speed(),0
    for _ in range(50): r.tick(out); s+=r.speed()*.02
    p=r.pose(); dy=math.remainder(p[2]-p0[2],2*math.pi)
    return j,r.lean_angle(),dy,s,s/dy if abs(dy)>1e-3 else 99,r.speed(),reach,r.tilt(),r.trips,float(np.abs(r.d.actuator_force[r.act]).max())
if __name__=='__main__':
    with Pool(12) as p:
        for j,l,dy,s,R,v,re,ti,tr,f in p.map(run,[(k,w,s) for k in (1.,2.,4.,8.,20.) for w in (0.,.15,.3) for s in (1,-1) if s==1 or w==.15]):
            print(f'truck spring {j[0]:4.0f}  wrist weight {j[1]:.2f} kg  arm to {"left " if j[2]>0 else "right"}: lean {math.degrees(l):+.1f} deg, yaw {math.degrees(dy):+.1f} deg over {s:.2f} m, radius {R:+.2f} m, speed left {v:.2f}, tip {re.round(2)}, trips {tr}, torque {f:.1f}')
