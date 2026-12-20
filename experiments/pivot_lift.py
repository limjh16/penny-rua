import json
import math
from pathlib import Path
import mujoco
import numpy as np
from pennysim.board import JOINTS
from pennysim.flow import FLOW,TUCK
from pennysim.rig import Rig,Kinematics
from pennysim.clearance import UnsafeStroke


def trial(candidate, depth, side_entry=False):
    k=Kinematics()
    r=Rig(FLOW,k)
    phase="deploy"
    samples=[]
    wheel_names=[f"wheel_{e}_{s}" for e in ("front","rear") for s in "lr"]
    wheel_ids=[r.m.geom(n).id for n in wheel_names]
    last=-1.
    def frame(r):
        nonlocal last
        if r.d.time-last<.019:
            return
        last=r.d.time
        forces=np.zeros(4)
        for i,c in enumerate(r.d.contact[:r.d.ncon]):
            if r.floor in c.geom:
                for j,g in enumerate(wheel_ids):
                    if g in c.geom:
                        f=np.zeros(6)
                        mujoco.mj_contactForce(r.m,r.d,i,f)
                        forces[j]+=abs(f[0])
        bottoms=[]
        for g in wheel_ids:
            z=abs(r.d.geom_xmat[g,8])
            bottoms.append(float(r.d.geom_xpos[g,2]-FLOW.wheel_radius*math.sqrt(max(0,1-z*z))-FLOW.wheel_width*z/2))
        w,x,y,z=r.d.qpos[3:7]
        pitch=-math.asin(np.clip(2*(w*y-z*x),-1,1))
        roll=math.atan2(2*(w*x+y*z),1-2*(x*x+y*y))
        samples.append(dict(t=float(r.d.time),phase=phase,pitch_up_deg=math.degrees(pitch),
            roll_deg=math.degrees(roll),pose=r.pose().tolist(),wheel_bottom_m=bottoms,
            wheel_normal_n=forces.tolist(),peak_torque_nm=float(abs(r.d.actuator_force[r.act]).max()),
            tip_world_m=r.d.site_xpos[r.tip].tolist()))
    r.on_frame=frame
    q=np.array(candidate["joints_rad"])
    target=np.array([candidate["x_m"]-FLOW.arm_x,candidate["y_m"],-FLOW.deck_top])
    lean=candidate["lean_rad"]
    def solve(z,seed):
        goal=target.copy(); goal[2]=z
        result,error=k.ik(goal,lean,seed,0.)
        if error>.0005:
            raise ValueError("Unreachable lift/deploy target")
        return result
    report=dict(x_m=candidate["x_m"],y_m=candidate["y_m"],lean_rad=lean,depth_m=depth,side_entry=side_entry)
    try:
        r.joints_to(np.r_[r.q[0],TUCK],speed=.3)
        r.joints_to(np.r_[q[0],TUCK],speed=.3)
        high=solve(target[2]+.12,q)
        hover=solve(target[2]+.035,high)
        if side_entry:
            side_target=target.copy()
            side_target[1]=.10
            side_high,error=k.ik(side_target+np.array([0.,0.,.06]),lean,q,0.)
            if error>.0005:
                raise ValueError("Side hover unreachable")
            r.joints_to(np.r_[side_high[0],TUCK],speed=.3)
            r.joints_to(side_high,speed=.3)
            side_low=side_target+np.array([0.,0.,.010])
            r.line(side_target+np.array([0.,0.,.06]),side_low,.025,lean,lean)
            near=target+np.array([0.,0.,.010])
            r.line(side_low,near,.025,lean,lean)
            hover=r.q.copy()
        else:
            r.joints_to(high,speed=.3)
            r.joints_to(hover,speed=.25)
        phase="plant"
        pressed=solve(target[2]-depth,hover)
        r.joints_to(pressed,speed=.12)
        phase="lift_hold"
        r.hold(.6)
        phase="lower"
        r.joints_to(hover,speed=.12)
        r.hold(.4)
        phase="recover"
        if side_entry:
            r.line(near,side_low,.025,lean,lean)
            r.line(side_low,side_target+np.array([0.,0.,.06]),.025,lean,lean)
            r.joints_to(np.r_[r.q[0],TUCK],speed=.25)
        else:
            r.joints_to(high,speed=.25)
            r.joints_to(np.r_[q[0],TUCK],speed=.25)
        r.hold(.4)
        hold=[s for s in samples if s["phase"]=="lift_hold"]
        stable=[s for s in hold if min(s["wheel_bottom_m"][:2])>.003 and min(s["wheel_normal_n"][2:])>1.]
        maxroll=max(abs(s["roll_deg"]) for s in samples)
        maxtorque=max(s["peak_torque_nm"] for s in samples)
        report.update(completed=True,tracking_trip=bool(r.s["trip"]),
            max_roll_deg=maxroll,max_pitch_up_deg=max(s["pitch_up_deg"] for s in samples),
            peak_torque_nm=maxtorque,stable_front_lift_samples=len(stable),hold_samples=len(hold),
            nominal_lift_candidate=bool(len(stable)>=20 and not r.s["trip"] and maxroll<8 and maxtorque<.85*FLOW.torque_limit))
    except (UnsafeStroke,ValueError) as exc:
        report.update(completed=False,error=str(exc),nominal_lift_candidate=False)
    report["samples"]=samples
    return report


def main():
    screen=json.loads(Path("results/pivot-static-screen.json").read_text())
    chosen=[]
    for row in screen["best"]:
        if all(abs(row["x_m"]-r["x_m"])+abs(row["y_m"]-r["y_m"])>.01 for r in chosen):
            chosen.append(row)
        if len(chosen)==3:
            break
    results=[]
    for row in chosen:
        for depth in (.003,.008,.015):
            result=trial(row,depth)
            results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k!="samples"}),flush=True)
            Path("results/pivot-lift-screen.json").write_text(json.dumps(dict(
                kind="offline_lift_dynamics",model="unmeasured nominal FLOW",trials=results),indent=2)+"\n")


if __name__=="__main__":
    main()
