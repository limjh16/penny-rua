import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
import mujoco
import numpy as np
from pennysim.board import JOINTS,build
from pennysim.flow import FLOW
from pennysim.rig import Kinematics
from pennysim.clearance import Sweep,UnsafeStroke
from pennysim.servo_limits import ST3215_12V


class TrialStop(RuntimeError):
    pass


class Simulation:
    DT=.02
    def __init__(self,x=.305,lean=-.45,budget="stall",shoulder_gain=None,y=0.,lift_mm=8.,truck_stiffness=2.):
        self.x,self.lean,self.budget=x,lean,budget
        self.y,self.lift_mm=y,lift_mm
        self.k=Kinematics()
        self.b=ST3215_12V.for_simulation(replace(FLOW,truck_stiffness=truck_stiffness),budget=budget)
        self.m=build(self.b);self.d=mujoco.MjData(self.m)
        self.qa=[int(self.m.joint("arm_"+n).qposadr[0]) for n in JOINTS]
        self.act=[self.m.actuator("arm_"+n).id for n in JOINTS]
        if shoulder_gain is not None:
            j=self.act[1]
            self.m.actuator_gainprm[j,0]=shoulder_gain
            self.m.actuator_biasprm[j,1]=-shoulder_gain
        self.floor=self.m.geom("floor").id
        self.base=self.m.body("arm_base_link").id
        self.board=self.m.body("board").id
        self.tip=self.m.site("arm_gripper_frame").id
        self.wheels=[self.m.geom("wheel_"+e+"_"+s).id for e in ("front","rear") for s in "lr"]
        self.fingers=set()
        for g in range(self.m.ngeom):
            if self.m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
                name=self.m.mesh(int(self.m.geom_dataid[g])).name
                if "fixed_finger" in name or "moving_finger" in name:
                    self.fingers.add(g)
        hover=np.array([x-FLOW.arm_x,y,-.075])
        solutions=[self.k.ik(hover,lean,[0,a,b,c,0.],0.) for a,b,c in ((.8,0,1),(1,-.5,1),(.6,.2,.5))]
        self.ref,error=min(solutions,key=lambda v:v[1])
        if error>.0005:
            raise TrialStop("Prepared hover unreachable")
        self.d.qpos[self.qa]=self.ref
        self.d.ctrl[self.act]=self.ref
        mujoco.mj_forward(self.m,self.d)
        self.guard=Sweep(self.m);self.command_guard=Sweep(self.m)
        self.guard.check([*self.ref,0.]);self.command_guard.check([*self.ref,0.])
        self.queue=[self.ref.copy()]*2
        self.phase="settle_hover";self.trace=[];self.states=[];self.lift_snapshot=None
        self.history=[];self.last_ref=self.ref.copy()
        self.shoulder_gain=float(self.m.actuator_gainprm[self.act[1],0])

    def measurement(self):
        normals=np.zeros(4);tip_force=0.;unexpected=[]
        for i,c in enumerate(self.d.contact[:self.d.ncon]):
            if self.floor not in c.geom:
                continue
            pair=set(map(int,c.geom));f=np.zeros(6)
            mujoco.mj_contactForce(self.m,self.d,i,f)
            for j,g in enumerate(self.wheels):
                if g in pair:normals[j]+=abs(f[0])
            if pair&self.fingers:
                tip_force+=abs(f[0])
            for g in pair-{self.floor}-set(self.wheels)-self.fingers:
                if self.m.body(int(self.m.geom_bodyid[g])).name.startswith("arm_"):
                    unexpected.append(self.m.body(int(self.m.geom_bodyid[g])).name)
        bottoms=[]
        for g in self.wheels:
            z=abs(self.d.geom_xmat[g,8])
            bottoms.append(float(self.d.geom_xpos[g,2]-self.b.wheel_radius*math.sqrt(max(0,1-z*z))-self.b.wheel_width*z/2))
        R=self.d.xmat[self.board].reshape(3,3)
        rear=np.mean([self.d.geom_xpos[g] for g in self.wheels[2:]],axis=0)
        return dict(t=float(self.d.time),phase=self.phase,wheel_bottom_m=bottoms,
            wheel_normal_n=normals.tolist(),tip_normal_n=float(tip_force),
            yaw_deg=math.degrees(math.atan2(R[1,0],R[0,0])),
            pitch_up_deg=math.degrees(math.asin(np.clip(R[2,0],-1,1))),
            roll_deg=math.degrees(math.atan2(R[2,1],R[2,2])),rear_axle_m=rear.tolist(),
            tip_world_m=self.d.site_xpos[self.tip].tolist(),
            torque_nm=self.d.actuator_force[self.act].tolist(),
            unexpected_floor_contacts=unexpected)

    def tick(self,q):
        q=np.asarray(q)
        v=(q-self.last_ref)/self.DT
        if abs(v).max()>2.5001:
            raise TrialStop("Command exceeds existing speed ceiling")
        self.command_guard.check([*q,0.])
        self.queue.append(q.copy());target=self.queue.pop(0)
        self.d.ctrl[self.act]=target
        for _ in range(round(self.DT/self.m.opt.timestep)):
            mujoco.mj_step(self.m,self.d)
            self.guard.check(self.d.qpos[self.guard.joints])
        lag=np.abs(q-self.d.qpos[self.qa])
        row=self.measurement();row["joint_error_rad"]=lag.tolist()
        self.trace.append(row);self.states.append(self.d.qpos.copy())
        self.history.append(row);self.ref=q.copy();self.last_ref=q.copy()
        if (lag>.1+.11*np.abs(v)).any():
            raise TrialStop("Simulated RUA tracking protection")
        if (lag*np.array([245.,298.,328.,274.,265.])>80).any():
            raise TrialStop("Simulated load-lead protection")
        if row["unexpected_floor_contacts"]:
            raise TrialStop("Non-finger arm contact with floor")
        if abs(row["roll_deg"])>8:
            raise TrialStop("Sideways tilt exceeds experiment bound")
        return row

    def hold(self,seconds):
        for _ in range(round(seconds/self.DT)):
            self.tick(self.ref)

    def solve(self,p,seed=None,lean=None):
        q,error=self.k.ik(p,self.lean if lean is None else lean,
                          self.ref if seed is None else seed,0.)
        if error>.0005:
            raise TrialStop("Requested contact path unreachable")
        return q

    def move(self,goal,speed=.35):
        a=self.ref.copy();span=float(abs(goal-a).max())
        duration=max(.25,1.875*span/speed,math.sqrt(5.78*span/5.),(60*span/80.)**(1/3))
        n=math.ceil(duration/self.DT)
        for i in range(1,n+1):
            u=i/n;u=u**3*(10-15*u+6*u*u)
            self.tick(a+u*(goal-a))

    def lifted(self,minimum=.003):
        recent=self.history[-15:]
        return len(recent)==15 and all(min(r["wheel_bottom_m"][:2])>minimum
            and min(r["wheel_normal_n"][2:])>2 and r["tip_normal_n"]>3
            for r in recent)

    def run(self,yaw_target=5.):
        report=dict(kind="free_dynamics_rigid_finger_lift_yaw",contact_x_board_m=self.x,
            contact_y_board_m=self.y,initial_min_front_clearance_mm=self.lift_mm,
            lean_rad=self.lean,torque_budget=self.budget,torque_cap_nm=self.b.torque_limit,
            shoulder_gain_nm_per_rad=self.shoulder_gain,prepared_hover_start=True,
            mass_kg=float(self.m.body_mass.sum()),truck_stiffness_nm_rad=self.b.truck_stiffness,
            lift_success=False,yaw_success=False,primitive_success=False)
        try:
            self.hold(.8)
            initial=self.measurement()
            report["initial_measurement"]=initial
            for z in np.arange(-.080,-.131,-.005):
                self.phase="plant_press"
                q=self.solve([self.x-FLOW.arm_x,self.y,float(z)])
                self.move(q)
                self.phase="lift_hold";self.hold(.40)
                row=self.measurement()
                print(json.dumps(dict(stage="press",target_z=float(z),**row)),flush=True)
                if self.lifted(minimum=self.lift_mm/1000):
                    report["lift_success"]=True
                    report["lift_target_z_m"]=float(z)
                    report["lift_measurement"]=row
                    self.lift_snapshot=dict(qpos=self.d.qpos.tolist(),measurement=row)
                    break
            if not report["lift_success"]:
                raise TrialStop("No stable two-front-wheel lift in checked depth range")
            self.phase="yaw"
            R0=self.d.xmat[self.base].reshape(3,3).copy()
            base0=self.d.xpos[self.base].copy()
            pivot=np.mean([self.d.geom_xpos[g] for g in self.wheels[2:]],axis=0)
            actual_anchor=self.d.site_xpos[self.tip].copy()
            anchor=base0+R0@self.k.fk(self.ref)[0]
            report["yaw_preload_offset_world_m"]=(anchor-actual_anchor).tolist()
            base_offset=R0.T@(base0-pivot)
            yaw0=row["yaw_deg"];rear0=np.array(row["rear_axle_m"])
            knots=[self.ref.copy()]
            for angle in np.linspace(0,math.radians(yaw_target),31)[1:]:
                c,s=math.cos(angle),math.sin(angle)
                rz=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                desired=(rz@R0).T@(anchor-pivot)-base_offset
                knots.append(self.solve(desired,seed=knots[-1]))
            knots=np.array(knots)
            rate=np.gradient(knots,1/(len(knots)-1),axis=0)
            curvature=np.gradient(rate,1/(len(knots)-1),axis=0)
            duration=max(.8,1.875*float(abs(rate).max())/.45,
                math.sqrt((3.52*float(abs(curvature).max())+5.78*float(abs(rate).max()))/5.))
            for i in range(1,math.ceil(duration/self.DT)+1):
                u=min(1.,i*self.DT/duration)
                u=u**3*(10-15*u+6*u*u)
                q=np.array([np.interp(u,np.linspace(0,1,len(knots)),knots[:,j]) for j in range(5)])
                self.tick(q)
                last=self.measurement()
                if min(last["wheel_normal_n"][2:])<1.:
                    raise TrialStop("Rear wheel support lost during yaw")
                if min(last["wheel_bottom_m"][:2])<.001:
                    raise TrialStop("Front clearance fell below the 1 mm experiment bound during yaw")
            self.phase="yaw_hold";self.hold(.30)
            last=self.measurement()
            achieved=math.degrees(math.remainder(math.radians(last["yaw_deg"]-yaw0),2*math.pi))
            drift=float(np.linalg.norm(np.array(last["rear_axle_m"])[:2]-rear0[:2]))
            report.update(yaw_target_deg=yaw_target,achieved_yaw_deg=achieved,rear_axle_drift_m=drift,
                yaw_measurement=last,yaw_success=bool(self.lifted() and achieved*yaw_target>0
                    and abs(achieved-yaw_target)<2 and drift<.03))
            self.phase="lower_and_release"
            current_p,_=self.k.fk(self.ref)
            for height in np.arange(current_p[2]+.005,-.074,.005):
                target=current_p.copy();target[2]=float(height)
                self.move(self.solve(target),speed=.45)
            self.phase="settled_after_turn";self.hold(.5)
            final=self.measurement()
            final_yaw=math.degrees(math.remainder(math.radians(final["yaw_deg"]-yaw0),2*math.pi))
            final_drift=float(np.linalg.norm(np.array(final["rear_axle_m"])[:2]-rear0[:2]))
            net_yaw=math.degrees(math.remainder(math.radians(final["yaw_deg"]-initial["yaw_deg"]),2*math.pi))
            net_drift=float(np.linalg.norm(np.array(final["rear_axle_m"])[:2]-np.array(initial["rear_axle_m"])[:2]))
            report.update(final_yaw_deg=final_yaw,final_rear_axle_drift_m=final_drift,
                net_board_yaw_deg=net_yaw,net_rear_axle_drift_m=net_drift,
                final_measurement=final,primitive_success=bool(report["yaw_success"]
                    and min(final["wheel_normal_n"])>1 and final["tip_normal_n"]<1
                    and abs(net_yaw-yaw_target)<2 and net_drift<.03))
        except (TrialStop,UnsafeStroke) as exc:
            report["stop_reason"]=str(exc)
        report["last_measurement"]=self.measurement()
        report["peak_joint_torque_nm"]=max((max(abs(v) for v in row["torque_nm"]) for row in self.trace),default=0.)
        report["seconds_above_12v_rated_torque"]=self.DT*sum(max(abs(v) for v in row["torque_nm"])>ST3215_12V.rated_torque_nm for row in self.trace)
        report["samples"]=self.trace
        report["lift_snapshot"]=self.lift_snapshot
        return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--x",type=float,default=.305);p.add_argument("--lean",type=float,default=-.45)
    p.add_argument("--budget",choices=("rated","stall"),default="stall")
    p.add_argument("--shoulder-gain",type=float)
    p.add_argument("--yaw",type=float,default=5.)
    p.add_argument("--y",type=float,default=0.)
    p.add_argument("--lift-mm",type=float,default=8.)
    p.add_argument("--truck-stiffness",type=float,default=2.)
    args=p.parse_args()
    name=f"lift-yaw-{args.x:.3f}-y{args.y:.3f}-{args.lean:.2f}-{args.budget}-kp{args.shoulder_gain}-lift{args.lift_mm:g}-yaw{args.yaw:g}-ks{args.truck_stiffness:g}-cycle"
    try:
        sim=Simulation(args.x,args.lean,args.budget,args.shoulder_gain,args.y,args.lift_mm,args.truck_stiffness)
        report=sim.run(args.yaw)
        Path("results/"+name+".json").write_text(json.dumps(report,indent=2)+"\n")
        np.savez_compressed("results/"+name+".npz",qpos=np.array(sim.states))
        print("RESULT",json.dumps({k:v for k,v in report.items() if k not in ("samples","lift_snapshot")}),flush=True)
    except (TrialStop,UnsafeStroke) as exc:
        Path("results/"+name+".json").write_text(json.dumps(dict(lift_success=False,yaw_success=False,stop_reason=str(exc)),indent=2)+"\n")
        print("SETUP REJECTED",str(exc),flush=True)


if __name__=="__main__":
    main()
