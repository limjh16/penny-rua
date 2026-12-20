import argparse
import contextlib
import json
import math
import numpy as np
from pathlib import Path
from experiments.lift_yaw_sim import Simulation,TrialStop
from pennysim.clearance import UnsafeStroke


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--truck-stiffness",type=float,required=True)
    p.add_argument("--direction",type=int,choices=(-1,1),required=True)
    args=p.parse_args()
    lift_mm=12. if args.truck_stiffness<=2. and args.direction>0 else 8.
    label=f"ks{args.truck_stiffness:g}-dir{args.direction:+d}-y20-lift{lift_mm:g}"
    root=Path("results/yaw-envelope");root.mkdir(exist_ok=True)
    summary=[]
    for magnitude in (3.,5.,8.,12.,20.):
        yaw=args.direction*magnitude
        bias=args.direction*.020
        report_path=root/f"{label}-command{magnitude:g}.json"
        with (root/f"{label}-command{magnitude:g}.log").open("w") as log:
            try:
                with contextlib.redirect_stdout(log):
                    sim=Simulation(x=.305,lean=-.45,budget="stall",y=bias,lift_mm=lift_mm,truck_stiffness=args.truck_stiffness)
                    report=sim.run(yaw)
                    np.savez_compressed(report_path.with_suffix(".npz"),qpos=np.array(sim.states))
            except (TrialStop,UnsafeStroke) as exc:
                report=dict(lift_success=False,yaw_success=False,primitive_success=False,stop_reason=str(exc))
        report_path.write_text(json.dumps(report,indent=2)+"\n")
        row={k:v for k,v in report.items() if k not in ("samples","lift_snapshot")}
        row.update(requested_yaw_deg=yaw,report=str(report_path))
        summary.append(row)
        (root/f"{label}-summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(json.dumps(dict(requested_yaw_deg=yaw,truck_stiffness=args.truck_stiffness,
            primitive_success=report.get("primitive_success",False),
            net_board_yaw_deg=report.get("net_board_yaw_deg"),
            pivot_yaw_deg=report.get("achieved_yaw_deg"),
            stop_reason=report.get("stop_reason"),peak_joint_torque_nm=report.get("peak_joint_torque_nm"))),flush=True)
        if not report.get("primitive_success",False):
            break


if __name__=="__main__":
    main()
