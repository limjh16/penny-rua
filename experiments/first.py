import time
from dataclasses import asdict
from pennysim.rig import *
k=Kinematics()
print('mass', build(Board()).body_subtreemass[0])
# reach map at floor level
for lean in (-.3,0,.3,.6):
    row=[]
    for x in np.arange(.14,.46,.02):
        e=min(k.ik([x,0,-.10],lean,[0,a,b,c,0])[1] for a in(-.6,0,.6) for b in(-.6,.2,1) for c in(.3,1,1.5))
        row.append(f'{x:.2f}:{e*1000:.0f}')
    print('lean',lean,' '.join(row))
for name,kw in {'pull':dict(start=(.34,0),end=(.22,0),lean=(.4,0.)),'push':dict(start=(.22,0),end=(.34,0),lean=(0.,.4)),
  'left side back':dict(start=(.12,.22),end=(-.02,.22)),'sideways at nose':dict(start=(.28,-.06),end=(.28,.06))}.items():
    t=time.time(); r=Rig(kin=k); rep=r.stroke(**kw); print(name,{a:(round(v,3) if isinstance(v,float) else v) for a,v in asdict(rep).items()},'wall',round(time.time()-t,1))
