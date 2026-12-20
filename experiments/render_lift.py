import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pennysim.board import build
from pennysim.flow import FLOW
from pennysim.servo_limits import ST3215_12V


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--out",type=Path,default=Path("results/simulated-lift.png"))
    args=parser.parse_args()
    report=json.loads(args.report.read_text())
    if not report.get("lift_success") or not report.get("lift_snapshot"):
        raise ValueError("No successful simulated lift snapshot to render")
    state=report["lift_snapshot"]
    m=build(ST3215_12V.for_simulation(FLOW,budget=report["torque_budget"]))
    d=mujoco.MjData(m);d.qpos[:]=state["qpos"];mujoco.mj_forward(m,d)
    renderer=mujoco.Renderer(m,height=720,width=1280)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=[.045,0.,.100]
    camera.distance=.98;camera.azimuth=105.;camera.elevation=-13.
    renderer.update_scene(d,camera)
    main_view=Image.fromarray(renderer.render().copy())
    camera.lookat[:]=[FLOW.wheelbase/2,0.,.030]
    camera.distance=.24;camera.azimuth=90.;camera.elevation=-1.5
    renderer.update_scene(d,camera)
    inset=Image.fromarray(renderer.render().copy()).resize((430,242))
    renderer.close()
    canvas=Image.new("RGB",(1280,950),(244,247,249))
    canvas.paste(main_view,(0,88))
    draw=ImageDraw.Draw(canvas)
    regular="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    def font(size,strong=False):
        try:return ImageFont.truetype(bold if strong else regular,size)
        except OSError:return ImageFont.load_default()
    draw.text((26,15),"SIMULATION | Front wheels lifted",font=font(30,True),fill=(22,42,54))
    draw.text((27,53),"Free board dynamics · rigid fingers · arm starts already hovering",font=font(18),fill=(64,83,96))
    canvas.paste(inset,(825,535))
    draw.rectangle((822,532,1258,780),outline=(23,55,70),width=3)
    draw.rectangle((825,757,1255,780),fill=(23,55,70))
    draw.text((835,757),"Front-wheel ground clearance: close-up",font=font(15),fill="white")
    row=state["measurement"]
    clear=[1000*z for z in row["wheel_bottom_m"][:2]]
    rear=row["wheel_normal_n"][2:]
    draw.rectangle((0,809,1280,950),fill=(244,247,249))
    draw.text((26,822),f"Front clearance: {clear[0]:.1f} / {clear[1]:.1f} mm    Rear support: {rear[0]:.1f} / {rear[1]:.1f} N",font=font(23,True),fill=(22,42,54))
    draw.text((26,858),f"Finger reaction: {row['tip_normal_n']:.1f} N    Pitch: {row['pitch_up_deg']:.2f} deg    Nominal mass: {report['mass_kg']:.2f} kg",font=font(20),fill=(42,65,79))
    draw.text((26,893),f"Assumed torque cap: {report['torque_cap_nm']:.2f} N m ({report['torque_budget']}); 12 V rated load: 0.98 N m",font=font(18),fill=(142,72,24))
    draw.text((26,921),"Hardware lift and reset/deployment path are unverified. This is not a physical test result.",font=font(16),fill=(87,99,109))
    args.out.parent.mkdir(parents=True,exist_ok=True);canvas.save(args.out)
    print(args.out)


if __name__=="__main__":
    main()
