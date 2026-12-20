import sys
from multiprocessing import Pool
from dataclasses import replace
from pennysim.skate import *
from pennysim.flow import *
from pennysim.rig import Kinematics
K=None
def go(j,rec=None,course=__import__('os').environ.get('COURSE','flow')):
    global K; K=K or Kinematics(); i,b=j; goal,cones,route=FLOW_COURSES[course]; rg=np.random.default_rng(i)
    r=Skater(replace(b,obstacles=cones),K); cone={r.m.geom(f'cone{n}').id for n in range(len(cones))}; hits=set()
    ready(r)
    S=Skate(K,goal,cones,depth=int(__import__('os').environ.get('DEPTH',4))); t0=r.d.time; far=0; mv=0; tl=0
    while r.d.time-t0<600:
        p=r.pose(); g,l=S.step(r.ref,p+rg.normal(0,[.005,.005,.01]),r.speed(),r.d.time-t0)
        if S.end: break
        r.tick(g,l); mv+=r.speed()>.04; tl=max(tl,r.tilt())
        if r.tilt()>.8: break
        for c in r.d.contact[:r.d.ncon]:
            h=cone&set(map(int,c.geom))
            if h and r.floor not in c.geom: hits|=h
        far=max(far,np.hypot(*(S.plan.path-p[:2]).T).min())
        if rec is not None: rec.append(r.d.qpos.copy())
    T=r.d.time-t0; miss=math.dist(r.pose()[:2],goal); return dict(i=i,ok=bool(S.end=='finished' and not hits and not r.trips and not r.scrapes and miss<.5),miss=round(miss,2),done=S.end,T=round(T),strokes=len(S.log),hits=len(hits),trips=r.trips,scrapes=r.scrapes,moving=round(mv*.02/T,2),offroute=round(float(far),2),tilt=round(tl,2),speed=round(math.dist((0,0),r.pose()[:2])/T,3),k=round(b.truck_stiffness,1)),S.log
if __name__=='__main__':
    r=np.random.default_rng(4); ws=[FLOW]+[replace(FLOW,truck_stiffness=r.uniform(1.7,2.5),tip_friction=r.uniform(.5,1.),wheel_friction=r.uniform(.6,1.),rolling_coefficient=r.uniform(.01,.02),deck_top=r.uniform(FLOW.deck_top-.004,FLOW.deck_top+.004),board_mass=r.uniform(1.75,2.05)) for _ in range(29)]
    with Pool(4) as p:
        R=list(p.imap(go,enumerate(ws))); v=[o for o,_ in R]; med=lambda k:round(float(np.median([o[k] for o in v])),3)
        print('flowrun STRETCH',STRETCH,'clean finishes %d/%d'%(sum(o['ok'] for o in v),len(v)),'hits',sum(o['hits']>0 for o in v),'trips',sum(o['trips']>0 for o in v),'scrapes',sum(o['scrapes']>0 for o in v),{k:med(k) for k in('T','strokes','moving','offroute','speed','miss')},'worst offroute',max(o['offroute'] for o in v))
        for o,l in R:
            if not o['ok']: print('flowrun   bad',{k:o[k] for k in('i','T','hits','trips','scrapes','offroute','miss','k')})
            if o['i']==0: print('flowrun nominal',[('R' if x['side']>0 else 'L',x['carve']) for x in l])
