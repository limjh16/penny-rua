"""Two tools for the LLM: look and skate_to. One skate_to call skates the whole course.

The tool picks the line between the cones, kicks, carves, learns how this board turns and re-plans after every
stroke. It only comes back when it has arrived or when it needs a decision.

  BOARD=flow .venv-rua/bin/python skate_agent.py serve park
  .venv-rua/bin/python skate_agent.py call skate_to '{}'
"""
import sys
from skate_rua import *
from hebbian_rua import RuaClient
from penny_tools import PennyTools, JobMove, JobJointsGoal, JobGripper
from pennysim.flow import *

D = Path(os.environ.get("DIR", "/tmp/penny-srv")); SOCK = D / "tools.sock"
TOOLS = [
    dict(name="look", description="Scene in metres: board, finish, cones (numbered). x is forward from the start, y is left.",
         parameters={"type": "object", "properties": {}, "additionalProperties": False}),
    dict(name="skate_to", description="Skate to a point (default: the finish), avoiding every cone. Handles the route, kicks, leaning turns and "
         "re-planning by itself; returns when it arrives, or with a reason if it needs you. Takes 1-2 minutes. Use pass_side only if you care which side of a cone it goes.",
         parameters={"type": "object", "properties": {
             "x": {"type": "number"}, "y": {"type": "number"},
             "pass_side": {"type": "object", "description": 'e.g. {"2": "left"}', "additionalProperties": {"enum": ["left", "right"]}}}, "additionalProperties": False}),
]
REST = [0., *[float(x) for x in TUCK]]


class SkateAgent:
    def __init__(self, tools, course): self.t = tools; self.goal, self.cones, _ = FLOW_COURSES[course]; self.log, self.learned = [], None

    def board(self): return json.loads((D / "board.json").read_text())

    async def ready(self):
        await self.t.arm.enable()
        return await self.t._run([JobMove(goal=JobJointsGoal(joints=REST), max_joint_speed=1.0), JobGripper(gripper_opening=0.)], "Tuck the arm")

    async def look(self):
        b = self.board(); r = lambda v: round(v, 2)
        return dict(board=[r(b["x"]), r(b["y"])], heading_deg=round(math.degrees(b["yaw"])), finish=list(self.goal), cones={str(i + 1): [x, y] for i, (x, y, _) in enumerate(self.cones)}, touched=[i + 1 for i in b["hits"]])

    async def skate_to(self, x=None, y=None, pass_side=None):
        goal = (self.goal[0] if x is None else x, self.goal[1] if y is None else y); sides = {int(k) - 1: v for k, v in (pass_side or {}).items()}
        t0, trips, why, strokes = self.board()["t"], 0, None, 0
        while why is None:
            S = None
            try:
                async with self.t.arm.interactive_job() as job:
                    s = Stream(job, REST, .10); S = Skate(s.k, goal, self.cones, sides)
                    if self.learned: S.plan.bend, S.plan.stretch = self.learned
                    while S.end is None:
                        b = self.board(); n = len(S.log); g, lim = S.step(s.ref, np.array([b["x"], b["y"], b["yaw"]]), b["fwd"], b["t"])
                        if len(S.log) > n and S.end is None: self.log.append(S.log[-1]); (D / "calls.json").write_text(json.dumps(self.log)); strokes += 1
                        if S.end is None: await s.tick(g, lim)
                    for _ in range(70): await s.tick(np.array(REST), np.full(5, 1.2))
                why = S.end
            except Exception as e:                  # RUA stopped the arm: recover once or twice before bothering the LLM
                trips += 1; print("recovering", repr(e)[:300], flush=True)
                if trips > 2: why = "arm stopped by RUA three times"
                else: await asyncio.sleep(1); print(await self.ready(), flush=True)
            if S: self.learned = (S.plan.bend, S.plan.stretch)
        b = self.board(); out = dict(result="arrived" if why == "finished" else why, strokes=strokes, seconds=round(b["t"] - t0), distance_left=round(math.dist((b["x"], b["y"]), goal), 2), cones_touched=[i + 1 for i in b["hits"]])
        if trips: out["arm_recoveries"] = trips
        if why != "finished": out["scene"] = await self.look()
        return out


async def serve(course):
    # The streaming path solves IK again and retries automatically. Neither the
    # resulting trajectory nor its recovery is covered by the offline preflight.
    if FLOW.river:
        raise RuntimeError("Photo rig is offline only. Use ./dev ./penny-rua/lab from the project root.")
    async with RuaClient(f"http://127.0.0.1:{os.environ.get('PORT', 8792)}") as c, c.session(record=False):
        a = SkateAgent(PennyTools(c), course); print(await a.ready()); lock = asyncio.Lock()
        async def handle(r, w):
            q = json.loads(await r.readline())
            async with lock:
                try: out = await getattr(a, q["name"])(**q["arguments"]) if q["name"] in ("look", "skate_to") else dict(error="no such tool")
                except Exception as e: out = dict(error=repr(e)[:400])
            w.write(json.dumps(out).encode() + b"\n"); await w.drain(); w.close()
        SOCK.unlink(missing_ok=True); srv = await asyncio.start_unix_server(handle, str(SOCK)); print("tools ready", flush=True)
        while not (D / "stop").exists(): await asyncio.sleep(.3)
        srv.close()

async def call(name, args):
    r, w = await asyncio.open_unix_connection(str(SOCK)); w.write(json.dumps(dict(name=name, arguments=args)).encode() + b"\n"); await w.drain(); return (await r.readline()).decode().strip()

if __name__ == "__main__":
    if sys.argv[1] == "serve": asyncio.run(serve(sys.argv[2]))
    else: print(asyncio.run(call(sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})))
