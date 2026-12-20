import json
import math
from dataclasses import asdict
from pathlib import Path
import mujoco
import numpy as np
from pennysim.board import build,JOINTS
from pennysim.flow import FLOW
from pennysim.rig import Kinematics
from pennysim.clearance import Sweep,UnsafeStroke
from pennysim.servo_limits import ST3215_12V,ST3215_7V4,SOURCE,ARM_SOURCE


def main():
    m=build(FLOW);d=mujoco.MjData(m);k=Kinematics()
    qa=[int(m.joint("arm_"+j).qposadr[0]) for j in JOINTS]
    va=[int(m.joint("arm_"+j).dofadr[0]) for j in JOINTS]
    site=m.site("arm_gripper_frame").id;body=m.body("board").id
    W=float(m.body_mass.sum())*9.81;rear=-FLOW.wheelbase/2
    def evaluate(q,x,lean):
        d.qpos[:]=m.qpos0;d.qpos[qa]=q;mujoco.mj_forward(m,d)
        com=d.subtree_com[body].copy();tip=d.site_xpos[site].copy()
        fz=W*(com[0]-rear)/(tip[0]-rear)
        rear_total=W-fz
        rear_delta=(W*com[1]-fz*tip[1])/FLOW.wheel_y
        jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jacSite(m,d,jp,jr,site)
        tau=d.qfrc_bias[va]-jp[:,va].T@np.array([0.,0.,fz])
        peak=float(abs(tau).max())
        g=Sweep(m);g.check([*q,0.])
        theta=math.asin(.004/FLOW.wheelbase)
        ideal_down=(x-rear)*math.sin(theta)
        return dict(contact_x_board_m=x,contact_y_board_m=float(tip[1]),lean_rad=lean,
            joints_rad=np.asarray(q).tolist(),reaction_n=float(fz),com_m=com.tolist(),
            rear_reactions_n=[float((rear_total+rear_delta)/2),float((rear_total-rear_delta)/2)],
            joint_torque_nm=tau.tolist(),peak_torque_nm=peak,
            rated_12v_fraction=peak/ST3215_12V.rated_torque_nm,
            stall_12v_fraction=peak/ST3215_12V.stall_torque_nm,
            rated_7v4_fraction=peak/ST3215_7V4.rated_torque_nm,
            stall_7v4_fraction=peak/ST3215_7V4.stall_torque_nm,
            ideal_extra_down_for_4mm_front_lift_mm=1000*ideal_down,
            pitch_for_4mm_front_lift_deg=math.degrees(theta),
            nominal_clearance_mm=(g.minimum*1000).tolist())
    candidates=[]
    for x in (.295,.300,.305,.310,.315,.320,.340,.360,.380):
        for lean in (-.17,-.25,-.35,-.45,-.55):
            target=[x-FLOW.arm_x,0.,-.100]
            qs=[k.ik(target,lean,[0.,a,b,c,0.],0.) for a,b,c in ((.8,0.,1.),(1.,-.5,1.),(.6,.2,.5))]
            q,error=min(qs,key=lambda r:r[1])
            if error>.0005:
                continue
            try:
                row=evaluate(q,x,lean)
            except UnsafeStroke:
                continue
            candidates.append(row)
    candidates.sort(key=lambda r:r["peak_torque_nm"])
    stop=json.loads(Path("results/physical-nose-press-60mm-stop.json").read_text())
    q=np.array(stop["measured_joints"])
    position,rotation=k.fk(q)
    direction=position[:2]-np.array([.0388,0.]);direction/=np.linalg.norm(direction)
    lean=float(np.arctan2(rotation[:2,2]@direction,-rotation[2,2]))
    observed=evaluate(q,float(position[0]+FLOW.arm_x),lean)
    report=dict(kind="offline_rigid_finger_static_press_assessment",hardware_variant_verified=False,
        no_hardware_changes=True,sources=[SOURCE,ARM_SOURCE],
        candidate_servo_specs=[asdict(p) for p in (ST3215_12V,ST3215_7V4)],
        fingers="Rigid bodies; no finger bending correction. Servo tracking error remains modeled separately.",
        nominal_mass_kg=W/9.81,nominal_wheelbase_m=FLOW.wheelbase,
        recorded_hold_pose_assessment=observed,candidates=candidates,
        limitations=["Static lift-onset screening, not a validated reset/deployment or press trajectory",
          "Site force approximates the actual rigid-finger contact point",
          "Nominal mounting, mass, COM and floor height require current measurement",
          "No vendor stall duration or allowable duty cycle is established",
          "Present_Load percentage is not calibrated physical joint torque",
          "2.94 Nm model default was a stall assumption; rated budget is separately screened"])
    Path("results/press-feasibility-rigid.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(nominal_mass_kg=W/9.81,recorded_pose_peak_nm=observed["peak_torque_nm"],
        clear_candidates=len(candidates),rated_12v_feasible=sum(r["rated_12v_fraction"]<=1 for r in candidates),
        rated_7v4_feasible=sum(r["rated_7v4_fraction"]<=1 for r in candidates)),indent=2))
    for r in candidates[:5]:
        print(json.dumps(r))


if __name__=="__main__":
    main()
