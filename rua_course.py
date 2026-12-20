"""Drive an obstacle course through the real RUA server: look, pick one tool, repeat."""
import asyncio, json, math, os, sys, time
from pathlib import Path
import numpy as np
from hebbian_rua import RuaClient
from penny_tools import PennyTools
from pennysim.course import COURSES, choose, field

D = Path(os.environ.get("DIR", "/tmp/penny-srv"))
board = lambda: json.loads((D / "board.json").read_text())


class Limits:            # measured through RUA by experiments/rua_calibrate.py
    MAX_TURN, MAX_NUDGE, MAX_KICK = math.radians(29.8), .135, .173

    @staticmethod
    def turn_shift(v):      # a turn also slides the board a little
        a = abs(math.degrees(v)); g = [0, 6.3, 10.6, 17, 29.8]
        return float(np.interp(a, g, [0, .014, .012, .015, .025])), -math.copysign(float(np.interp(a, g, [0, .017, .028, .045, .073])), v)


async def settle(limit=6):
    t = time.time(); await asyncio.sleep(.2)
    while time.time() - t < limit and board()["v"] > .004: await asyncio.sleep(.1)
    return board()


async def main(course):
    goal, cones = COURSES[course]; rng = np.random.default_rng(0); log = []; f = field(goal, cones); end = "out of steps"
    async with RuaClient(f"http://127.0.0.1:{os.environ.get('PORT', 8792)}") as c, c.session(record=False):
        t = PennyTools(c); await t.ready(); t0 = time.time()
        for n in range(60):
            b = await settle(); pose = np.array([b["x"], b["y"], b["yaw"]])
            if math.dist(pose[:2], goal) < .12: end = "reached"; break
            act = choose(pose + rng.normal(0, [.01, .01, .02]), goal, cones, Limits, f)
            if act is None: end = "no path"; break
            name, v = act
            if name == "turn":
                half = float(np.interp(abs(math.degrees(v)), [0, 6.3, 10.6, 17, 29.8], [0, .03, .05, .08, .14]))
                r = await t.turn(-math.copysign(half, v))
            elif name == "kick": r = await t.kick()
            else: r = await t.nudge(min(.14, v + .004))
            log.append(dict(n=n, tool=name, value=round(v, 3), sim_t=b["t"], pose=pose.round(3).tolist(), **r)); print(log[-1], flush=True)
            if not r["ok"]: await t.ready()
        b = await settle()
    out = dict(end=end, strokes=len(log), failed=sum(not x["ok"] for x in log), hits=b["hits"], seconds=round(time.time() - t0, 1),
               distance=round(math.dist((b["x"], b["y"]), goal), 3), log=log)
    Path(f"results/rua_{course}.json").write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "log"})
    (D / "stop").touch()

asyncio.run(main(sys.argv[1]))
