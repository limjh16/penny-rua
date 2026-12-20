import asyncio, sys, time
from hebbian_rua import RuaClient


def find(o, key):
    if isinstance(o, dict):
        if o.get(key): return o[key]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            if (r := find(v, key)): return r


async def main(seconds):
    async with RuaClient("http://127.0.0.1:8792") as c:
        end = time.time()+seconds
        while True:
            s = await c.arm("arm").state(); t = None
            for get in (c.state, c.describe_robot, c.get_server_capabilities):
                t = t or find((await get()).model_dump(mode="json"), "temperatures_celsius")
            print(time.strftime("%X"), "temps", t, s.mode, s.fault, "tip", [round(x*1000, 1) for x in s.tool.position], "effort", s.measured_joint_efforts, flush=True)
            if time.time() > end: break
            await asyncio.sleep(8)
asyncio.run(main(float(sys.argv[1]) if len(sys.argv) > 1 else 0))
