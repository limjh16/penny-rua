import json
import math
from pathlib import Path

import mujoco
import numpy as np

from pennysim.board import JOINTS, build
from pennysim.clearance import Sweep, UnsafeStroke
from pennysim.flow import FLOW
from pennysim.rig import Kinematics


def screen():
    m=build(FLOW)
    d=mujoco.MjData(m)
    k=Kinematics()
    guard=Sweep(m)
    joints=[int(m.joint("arm_"+j).qposadr[0]) for j in JOINTS]
    dofs=[int(m.joint("arm_"+j).dofadr[0]) for j in JOINTS]
    tip=m.site("arm_gripper_frame").id
    board=m.body("board").id
    weight=float(m.body_mass.sum())*9.81
    rear_x=-FLOW.wheelbase/2
    rows=[]
    for x in np.linspace(.24,.44,6):
        for y in (-.15,-.10,-.05,0.,.05,.10,.15):
            for lean in (-.17,.0,.17):
                target=np.array([x-FLOW.arm_x,y,-FLOW.deck_top])
                pan=-math.atan2(y,target[0]-.0388)
                candidates=[k.ik(target,lean,[pan,a,b,c,0.],0.)
                            for a,b,c in ((1.,-.5,1.),(.6,.2,.5),(-.3,.8,.8))]
                q,error=min(candidates,key=lambda item:item[1])
                if error>.001:
                    continue
                try:
                    guard.check([*q,0.])
                except UnsafeStroke:
                    guard.previous=None
                    continue
                guard.previous=None
                d.qpos[:]=m.qpos0
                d.qpos[joints]=q
                mujoco.mj_forward(m,d)
                com=d.subtree_com[board].copy()
                p=d.site_xpos[tip].copy()
                lever=p[0]-rear_x
                if lever<=0:
                    continue
                fz=weight*(com[0]-rear_x)/lever
                nr=weight-fz
                delta=(weight*com[1]-fz*p[1])/FLOW.wheel_y
                rear=[float((nr+delta)/2),float((nr-delta)/2)]
                jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv))
                mujoco.mj_jacSite(m,d,jp,jr,tip)
                tau=d.qfrc_bias[dofs]-jp[:,dofs].T@np.array([0.,0.,fz])
                peak=float(abs(tau).max())
                rows.append(dict(x_m=float(x),y_m=float(y),lean_rad=lean,
                    joints_rad=q.tolist(),ik_error_m=error,com_m=com.tolist(),
                    tip_reaction_n=float(fz),rear_reactions_n=rear,
                    joint_torque_nm=tau.tolist(),peak_torque_nm=peak,
                    static_support_ok=bool(fz>0 and min(rear)>0),
                    model_torque_fraction=peak/FLOW.torque_limit))
    feasible=[r for r in rows if r["static_support_ok"] and r["model_torque_fraction"]<.8]
    feasible.sort(key=lambda r:r["model_torque_fraction"])
    report=dict(kind="quasi_static_screen_not_motion",mass_kg=weight/9.81,
        assumed_servo_limit_nm=FLOW.torque_limit,reachable_clear_endpoints=len(rows),
        supported_endpoints=sum(r["static_support_ok"] for r in rows),
        candidates_with_20pct_model_torque_reserve=len(feasible),best=feasible[:12],all=rows,
        limitations=["Nominal rig omits unmeasured mounting changes and any added Jetson mass",
          "Tip point reaction is approximate; floor contact geometry and compliance not solved",
          "Level-deck lift-onset estimate only; pitch/yaw dynamics and deployment path untested",
          "2.94 Nm is a model assumption, not verified available continuous servo torque"])
    path=Path("results/pivot-static-screen.json")
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({key:value for key,value in report.items() if key not in ("all","best")}))
    for row in feasible[:5]:
        print(json.dumps(row))


if __name__=="__main__":
    screen()
