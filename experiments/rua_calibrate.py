import asyncio, json, math, sys, time
from pathlib import Path
import numpy as np
from hebbian_rua import RuaClient
from penny_tools import PennyTools
B=Path('/tmp/penny-srv/board.json')
def board(): return json.loads(B.read_text())
async def settle():
    t=time.time()
    while time.time()-t<6:
        await asyncio.sleep(.15)
        if board()['v']<.004: return board()
    return board()
async def main():
    async with RuaClient() as c, c.session(record=False):
        t=PennyTools(c); await t.ready(); print('ready',board()['tilt'])
        for name,v in [('nudge',.06),('nudge',.12),('kick',1.0),('kick',1.6),('kick',2.3),('turn',.14),('turn',.08),('turn',.03),('turn',-.14),('turn',-.05)]:
            a=await settle(); t0=time.time()
            try: r=await getattr(t,name)(v)
            except Exception as e: r={'ok':False,'detail':repr(e)[:600]}
            T=time.time()-t0; b=await settle(); c_,s=math.cos(a['yaw']),math.sin(a['yaw']); dx,dy=b['x']-a['x'],b['y']-a['y']
            print(f"{name} {v}: ok={r['ok']} dx={c_*dx+s*dy:+.3f} dy={-s*dx+c_*dy:+.3f} yaw={math.degrees(math.remainder(b['yaw']-a['yaw'],2*math.pi)):+.1f}deg job {T:.1f}s {r['detail'] or ''}",flush=True)
            if not r['ok']:
                try: await t.ready()
                except Exception as e: print('ready failed',repr(e)[:300]); break
asyncio.run(main())
