"""Real-time skating video: low chase camera, overhead map, stroke captions."""
import json, math, sys
from dataclasses import replace
import imageio.v2 as imageio, mujoco, numpy as np
from PIL import Image, ImageDraw
from experiments.video import font
from pennysim.flow import FLOW, FLOW_COURSES
from pennysim.rig import Rig
def main(trace,log,course,out,speed,title,fps=30):
    z=np.load(trace); Q,T=z['qpos'],z['t']; J=json.load(open(log)); goal,cones,_=FLOW_COURSES[course]
    r=Rig(replace(FLOW,obstacles=cones)); m,d=r.m,r.d; m.light_diffuse[:]*=.6; m.vis.headlight.diffuse[:]=.25; m.vis.headlight.specular[:]=0; m.vis.quality.shadowsize=8192
    R=mujoco.Renderer(m,720,1280); I=mujoco.Renderer(m,200,760); cam=mujoco.MjvCamera(); cam.elevation=-17; cam.distance=1.5
    top=mujoco.MjvCamera(); top.lookat[:]=[goal[0]/2,0,0]; top.distance=3.0; top.elevation=-89.9; top.azimuth=90; f1,f2=font(26),font(20)
    w=imageio.get_writer(out,fps=fps,quality=7,macro_block_size=8); trail=[]; look=None; V=np.gradient(Q[:,0],T)**2+np.gradient(Q[:,1],T)**2; V=np.convolve(np.sqrt(V),np.ones(5)/5,'same')
    def disc(s,p,rad,col):
        if s.ngeom<s.maxgeom: mujoco.mjv_initGeom(s.geoms[s.ngeom],mujoco.mjtGeom.mjGEOM_CYLINDER,np.array([rad,.002,0]),np.array(p,float),np.eye(3).ravel(),np.array(col,np.float32)); s.ngeom+=1
    t0=J[0]['t']-.5; end=min(T[-1],J[-1]['t']+6.5)
    for t in np.arange(t0,end,speed/fps):
        i=min(int(np.searchsorted(T,t)),len(T)-1); a=0 if i==0 else (t-T[i-1])/(T[i]-T[i-1]); d.qpos[:]=Q[max(i-1,0)]*(1-a)+Q[i]*a; mujoco.mj_normalizeQuat(m,d.qpos); mujoco.mj_forward(m,d); x,y,yaw=r.pose()
        if not trail or math.dist(trail[-1],(x,y))>.04: trail.append((x,y))
        tgt=np.array([x+.1,y,.09]); look=tgt if look is None else look+.1*(tgt-look); cam.lookat[:]=look; cam.azimuth=125+20*math.sin(t/14); ims=[]
        for rr,c in ((R,cam),(I,top)):
            rr.update_scene(d,c); disc(rr.scene,(*goal,.003),.30,(.1,.75,.2,.7)); [disc(rr.scene,(*p,.002),.012 if rr is R else .022,(.9,.1,.5,1)) for p in trail]; ims.append(Image.fromarray(rr.render()))
        im,ins=ims; im.paste(ins,(504,14)); g=ImageDraw.Draw(im); g.rectangle((504,14,1264,214),outline='white',width=2); g.rectangle((0,652,1280,720),fill=(15,18,25)); g.text((18,657),title,font=f2,fill=(190,200,215))
        e=[k for k in J if k['t']<=t]; n=len(e); side='' if not e else ('right' if e[-1]['side']>0 else 'left'); roll=math.degrees(2*(d.qpos[3]*d.qpos[4]+d.qpos[5]*d.qpos[6]))
        g.text((18,684),f"stroke {n:2d}: {side:5s} kick    speed {V[i]:.2f} m/s    t = {t-t0:5.1f} s"+("" if speed==1 else f"   ({speed:g}x)"),font=f1,fill='white'); w.append_data(np.asarray(im))
    w.close(); print(out,'done',round(end-t0),'s')
main(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],float(sys.argv[5]),sys.argv[6])
