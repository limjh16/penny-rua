from dataclasses import replace
from multiprocessing import Pool
from pennysim.rig import *; from pennysim.primitives import *
K=None
def run(e):
    global K; K=K or Kinematics(); o=[]
    for f in (nudge_stroke(.12),kick_stroke(.4),pivot_stroke(.11)):
        r=Rig(replace(MOUNT,deck_top=.10+e/1000),K); r.floor_z=lambda:-.10; o.append(r.stroke(**f,coast=1.5))
    return e,o
if __name__=='__main__':
    with Pool(8) as p:
        for e,(n,k,t) in p.map(run,(-30,-20,-10,-5,0,4,7,10,13)): print(f'real deck {e:+d} mm vs told: nudge {n.dx*100:.1f} cm, kick {k.dx*100:.1f} cm, turn {math.degrees(t.yaw):.1f} deg, trips {n.trip+k.trip+t.trip}, peak load {max(n.peak_load,k.peak_load,t.peak_load):.2f}')
