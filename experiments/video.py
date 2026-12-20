"""Render a saved trace: chase camera, with an overhead map inset and captions. GPU (EGL)."""
import json, math, sys
from dataclasses import replace
import imageio.v2 as imageio, mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
from pennysim.course import COURSES
from pennysim.primitives import MOUNT
from pennysim.rig import Rig
def font(n):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf','/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        try: return ImageFont.truetype(f,n)
        except OSError: pass
    return ImageFont.load_default(n)
def render(trace,out,course=None,log=None,speed=4.,title='',fps=30,tmax=None):
    z=np.load(trace); Q,T=z['qpos'],z['t']; goal,cones=COURSES[course] if course else ((9,9),())
    r=Rig(replace(MOUNT,obstacles=cones)); m,d=r.m,r.d; m.light_diffuse[:]*=.55; m.vis.headlight.diffuse[:]=.25; m.vis.headlight.specular[:]=0; m.light_castshadow[:]=1; m.vis.quality.shadowsize=8192
    R=mujoco.Renderer(m,720,1280); I=mujoco.Renderer(m,300,480)
    opt=mujoco.MjvOption(); f1,f2=font(26),font(20); trail=[]
    top=mujoco.MjvCamera(); top.lookat[:]=[1.3,0,0]; top.distance=3.0; top.elevation=-89.9; top.azimuth=90
    cam=mujoco.MjvCamera(); cam.elevation=-24; cam.distance=1.25; look=None
    w=imageio.get_writer(out,fps=fps,quality=8,macro_block_size=8)
    def sphere(s,p,rad,col):
        if s.ngeom<s.maxgeom:
            mujoco.mjv_initGeom(s.geoms[s.ngeom],mujoco.mjtGeom.mjGEOM_CYLINDER,np.array([rad,.002,0]),np.array(p,float),np.eye(3).ravel(),np.array(col,np.float32)); s.ngeom+=1
    end=min(T[-1],tmax or 1e9)
    for t in np.arange(T[0],end,speed/fps):
        i=min(int(np.searchsorted(T,t)),len(T)-1); d.qpos[:]=Q[i]; mujoco.mj_forward(m,d); x,y,yaw=r.pose()
        if not trail or math.dist(trail[-1],(x,y))>.03: trail.append((x,y))
        tgt=np.array([x,y,.08]); look=tgt if look is None else look+.12*(tgt-look); cam.lookat[:]=look; cam.azimuth=70+12*math.sin(t/25)
        ims=[]
        for rr,c in ((R,cam),(I,top)):
            rr.update_scene(d,c,opt)
            if course: sphere(rr.scene,(goal[0],goal[1],.003),.12,(.1,.8,.2,.8))
            for p in trail: sphere(rr.scene,(*p,.002),.012 if rr is R else .02,(.9,.1,.5,1))
            ims.append(Image.fromarray(rr.render()))
        im,ins=ims; im.paste(ins,(1280-480-16,16)); dr=ImageDraw.Draw(im)
        dr.rectangle((1280-496,16,1280-16,316),outline='white',width=2)
        dr.rectangle((0,652,1280,720),fill=(15,18,25)); dr.text((18,658),title,font=f2,fill=(190,200,215))
        a=[e for e in (log or []) if e['sim_t']<=t]
        cap=f"t = {t-T[0]:5.1f} s   (shown at {speed:g}x)"
        if a:
            e=a[-1]; v=f"{math.degrees(e['value']):+.0f} deg" if e['tool']=='turn' else f"{e['value']*100:.0f} cm"; cap=f"tool call {e['n']+1}: {e['tool']}({v})     "+cap
        dr.text((18,684),cap,font=f1,fill='white'); w.append_data(np.asarray(im))
    w.close(); print(out,'done',round(end-T[0]),'s of sim')
if __name__=='__main__':
    a=sys.argv; j=json.load(open(a[4])) if a[4]!='-' else []; render(a[1],a[2],a[3],j['log'] if isinstance(j,dict) else j,speed=float(a[5]),title=a[6])
