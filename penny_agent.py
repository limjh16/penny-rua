"""The agent-facing tools: look, turn, kick, nudge. Serves them on a local socket, or runs an OpenAI loop.

  .venv-rua/bin/python penny_agent.py serve gauntlet        # keep the arm connected, wait for tool calls
  .venv-rua/bin/python penny_agent.py call turn '{"degrees": -20}'
"""
import asyncio, json, math, os, sys, time
from pathlib import Path
import numpy as np
from hebbian_rua import RuaClient
from penny_tools import PennyTools
from pennysim.course import COURSES, clear

D = Path(os.environ.get("DIR", "/tmp/penny-srv")); SOCK = D / "tools.sock"
num = lambda lo, hi, d: {"type": "number", "minimum": lo, "maximum": hi, "description": d}
obj = lambda **p: {"type": "object", "properties": p, "required": list(p), "additionalProperties": False}
TOOLS = [
    dict(name="look", description="Where the board, goal and cones are. Bearings are relative to the board's nose: positive is to the left. Costs nothing.", parameters=obj()),
    dict(name="turn", description="Turn the board on the spot by sweeping the floor with the fingertips. Positive turns left. Takes about 9 s and slides the board a few cm sideways. Refused if the board would hit a cone.", parameters=obj(degrees=num(-30, 30, "Angle, -30 to 30. Below 5 is too small to be worth it."))),
    dict(name="kick", description="One strong push: the board rolls about 17 cm straight ahead and coasts to a stop. Refused if a cone is in the way.", parameters=obj()),
    dict(name="nudge", description="One precise push straight ahead, held until the board stops.", parameters=obj(centimetres=num(3, 13, "Distance, 3 to 13."))),
]


class Agent:
    def __init__(self, tools, course):
        self.t, (self.goal, self.cones), self.log = tools, COURSES[course], []

    def board(self): return json.loads((D / "board.json").read_text())

    async def settled(self):
        t = time.time(); await asyncio.sleep(.2)
        while time.time() - t < 6 and self.board()["v"] > .004: await asyncio.sleep(.1)
        return self.board()

    def relative(self, b, x, y):
        return (round(100 * math.hypot(x - b["x"], y - b["y"])),
                round(math.degrees(math.remainder(math.atan2(y - b["y"], x - b["x"]) - b["yaw"], 2 * math.pi))))

    async def look(self):
        b = await self.settled(); d, a = self.relative(b, *self.goal); cones = []
        for x, y, r in self.cones:
            cd, ca = self.relative(b, x, y)
            side = cd * math.sin(math.radians(ca))
            cones.append(dict(distance_cm=cd, bearing_deg=ca, blocks_straight_path=bool(abs(ca) < 90 and abs(side) < 100 * (r + .076 + .035))))
        return dict(goal=dict(distance_cm=d, bearing_deg=a), reached=d < 12, cones=sorted(cones, key=lambda c: c["distance_cm"]),
                    board="56 cm long, 15 cm wide; distances are from its centre", cones_hit=len(b["hits"]))

    async def call(self, name, args):
        if name == "look": return await self.look()
        a = await self.settled(); v = {"turn": args.get("degrees"), "kick": 17.3, "nudge": args.get("centimetres")}[name]
        if name == "turn" and not 2 <= abs(v) <= 30 or name == "nudge" and not 3 <= v <= 13: return dict(ok=False, refused="out of range")
        end = [a["x"], a["y"], a["yaw"]]
        if name == "turn": P = [[a["x"], a["y"], a["yaw"] + math.radians(v) * u] for u in (.5, 1)]
        else: P = [[a["x"] + u * math.cos(a["yaw"]), a["y"] + u * math.sin(a["yaw"]), a["yaw"]] for u in (v / 200, v / 100, v / 100 + .04)]
        if not clear(np.array(P), self.cones, .025).all(): return dict(ok=False, refused="the board would hit a cone", look=await self.look())
        if name == "turn": r = await self.t.turn(-math.copysign(float(np.interp(abs(v), [0, 6.3, 10.6, 17, 29.8], [0, .03, .05, .08, .14])), v))
        elif name == "kick": r = await self.t.kick()
        else: r = await self.t.nudge(min(.14, v / 100 + .004))
        if not r["ok"]: await self.t.ready()
        self.log.append(dict(n=len(self.log), tool=name, value=math.radians(v) if name == "turn" else v / 100, sim_t=a["t"], **r))
        (D / "calls.json").write_text(json.dumps(self.log, indent=1)); b = await self.settled()
        return dict(ok=r["ok"], error=r["detail"], moved_cm=round(100 * math.dist((a["x"], a["y"]), (b["x"], b["y"]))),
                    turned_deg=round(math.degrees(math.remainder(b["yaw"] - a["yaw"], 2 * math.pi))), look=await self.look())


async def serve(course):
    async with RuaClient(f"http://127.0.0.1:{os.environ.get('PORT', 8792)}") as c, c.session(record=False):
        t = PennyTools(c); await t.ready(); agent, lock = Agent(t, course), asyncio.Lock()
        async def handle(r, w):
            q = json.loads(await r.readline())
            async with lock:
                try: out = await agent.call(q["name"], q["arguments"])
                except Exception as e: out = dict(ok=False, error=repr(e)[:500])
            w.write(json.dumps(out).encode() + b"\n"); await w.drain(); w.close()
        SOCK.unlink(missing_ok=True); s = await asyncio.start_unix_server(handle, str(SOCK)); print("tools ready", flush=True)
        while not (D / "stop").exists(): await asyncio.sleep(.3)
        s.close()


async def call(name, arguments):
    r, w = await asyncio.open_unix_connection(str(SOCK)); w.write(json.dumps(dict(name=name, arguments=arguments)).encode() + b"\n")
    await w.drain(); return json.loads(await r.readline())

if __name__ == "__main__":
    if sys.argv[1] == "serve": asyncio.run(serve(sys.argv[2]))
    else: print(json.dumps(asyncio.run(call(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))))
