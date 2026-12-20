import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pennysim.board import build
from pennysim.flow import FLOW
from pennysim.servo_limits import ST3215_12V


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--out",type=Path,default=Path("results/simulated-yaw.gif"))
    args=p.parse_args()
    report=json.loads(args.report.read_text())
    if not report.get("yaw_success"):
        raise ValueError("Report has no successful yaw trial")
    with np.load(args.report.with_suffix(".npz")) as saved:
        states=saved["qpos"].copy()
    samples=report["samples"]
    if len(states)!=len(samples):
        raise ValueError("Trace and physics states differ")
    m=build(ST3215_12V.for_simulation(FLOW,budget=report["torque_budget"]))
    d=mujoco.MjData(m)
    renderer=mujoco.Renderer(m,height=480,width=800)
    camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(camera)
    camera.lookat[:]=[.055,0.,.075];camera.distance=.98;camera.azimuth=106.;camera.elevation=-21.
    regular="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold="/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    def font(size,strong=False):
        try:return ImageFont.truetype(bold if strong else regular,size)
        except OSError:return ImageFont.load_default()
    lift=report["lift_measurement"]
    yaw0=lift["yaw_deg"];rear0=np.array(lift["rear_axle_m"])
    initial_yaw=math.radians(yaw0)
    lift_index=min(range(len(samples)),key=lambda i:abs(samples[i]["t"]-lift["t"]))
    start=max(0,lift_index-70)
    indices=list(range(start,len(states),7))
    if indices[-1]!=len(states)-1:indices.append(len(states)-1)
    board=m.body("board").id
    frames=[]
    def floor_point(xy):
        return (1000-float(xy[1])*410,425-float(xy[0])*410)
    for index in indices:
        d.qpos[:]=states[index];mujoco.mj_forward(m,d)
        row=samples[index]
        renderer.update_scene(d,camera)
        view=Image.fromarray(renderer.render().copy())
        canvas=Image.new("RGB",(1200,680),(243,247,249));draw=ImageDraw.Draw(canvas)
        draw.text((22,12),"SIMULATION | Ground-supported rear-wheel yaw",font=font(27,True),fill=(21,46,60))
        draw.text((23,48),"Saved MuJoCo physics states · rigid fingers · nominal 12 V peak-torque model",font=font(17),fill=(70,91,104))
        canvas.paste(view,(0,85))
        draw.rectangle((805,85,1199,565),fill=(232,239,242))
        draw.text((824,100),"GROUND TRUTH · TOP VIEW",font=font(18,True),fill=(23,54,68))
        rear=np.array(row["rear_axle_m"])
        original_nose=rear0[:2]+np.array([math.cos(initial_yaw),math.sin(initial_yaw)])*.455
        draw.line([floor_point(rear0[:2]),floor_point(original_nose)],fill=(155,164,173),width=3)
        R=d.xmat[board].reshape(3,3);origin=d.xpos[board]
        corners=[]
        for x,y in ((-.2875,-.0725),(.2875,-.0725),(.2875,.0725),(-.2875,.0725)):
            corners.append(floor_point((origin+R@np.array([x,y,0.]))[:2]))
        draw.polygon(corners,fill=(29,140,171),outline=(10,65,83),width=2)
        nose=origin+R@np.array([.2875,0.,0.])
        draw.line([floor_point(rear[:2]),floor_point(nose[:2])],fill=(255,224,108),width=4)
        rx,ry=floor_point(rear[:2]);draw.ellipse((rx-5,ry-5,rx+5,ry+5),fill=(196,48,58))
        tip=row["tip_world_m"];tx,ty=floor_point(tip[:2])
        draw.ellipse((tx-6,ty-6,tx+6,ty+6),fill=(50,149,69),outline=(14,84,27),width=2)
        draw.text((822,465),"Grey: heading at lift",font=font(16),fill=(77,95,108))
        draw.text((822,492),"Red: rear axle midpoint",font=font(16),fill=(155,45,53))
        draw.text((822,519),"Green: fingertip frame",font=font(16),fill=(32,115,51))
        yaw=math.degrees(math.remainder(math.radians(row["yaw_deg"]-yaw0),2*math.pi))
        drift=np.linalg.norm(rear[:2]-rear0[:2])*1000
        clears=np.array(row["wheel_bottom_m"][:2])*1000
        phase={"plant_press":"Pressing","lift_hold":"Lift hold","yaw":"Yaw","yaw_hold":"Yaw hold"}.get(row["phase"],row["phase"])
        draw.rectangle((0,565,1200,680),fill=(243,247,249))
        draw.text((22,577),f"{phase}    Yaw since lift: {yaw:+.2f} deg    Rear-axle drift: {drift:.2f} mm",font=font(23,True),fill=(21,46,60))
        draw.text((22,614),f"Front clearance: {clears[0]:.1f} / {clears[1]:.1f} mm    Rear support: {row['wheel_normal_n'][2]:.1f} / {row['wheel_normal_n'][3]:.1f} N",font=font(20),fill=(43,70,87))
        draw.text((22,650),"2.94 N m stall cap exceeds 0.98 N m rated load. Hardware and servo stiffness remain unverified.",font=font(16),fill=(141,74,31))
        frames.append(canvas)
    renderer.close()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    durations=[140]*len(frames);durations[-1]=1800
    frames[0].save(args.out,save_all=True,append_images=frames[1:],duration=durations,loop=0,optimize=False)
    frames[-1].save(args.out.with_suffix(".png"))
    print(json.dumps(dict(animation=str(args.out),final_frame=str(args.out.with_suffix(".png")),frames=len(frames),bytes=args.out.stat().st_size)))


if __name__=="__main__":
    main()
