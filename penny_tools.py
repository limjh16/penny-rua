"""Skateboarding tools on top of RUA: nudge, kick and turn. These are what the agent calls.

Each stroke is ONE continuous RUA move: hover, touch down, sweep, lift. The floor contact happens
at waypoints, so the move still settles in free air and RUA reports it as completed.
"""
import math

import numpy as np
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import ArmMode, JobGripper, JobJointsGoal, JobMove, JobRunCompleted, JobWaypoint

from pennysim.primitives import kick_stroke, nudge_stroke, pivot_stroke
from pennysim.rig import Kinematics

READY = [0.0, -1.2, 1.2, 0.9, 0.0]


class PennyTools:
    def __init__(self, client: RuaClient, arm="arm", deck=0.10, speed=2.0):
        self.client, self.arm, self.deck, self.speed = client, client.arm(arm), deck, speed
        self.k = Kinematics()

    async def ready(self):
        if (await self.arm.state()).mode != ArmMode.holding:
            r = await self.arm.enable()
            if not r.completed: raise RuntimeError(f"enable: {r}")
        await self._run([JobMove(goal=self._j(READY), max_joint_speed=1.0), JobGripper(gripper_opening=0.0)], "Get ready to push")

    def _j(self, q): return JobJointsGoal(joints=[float(x) for x in q])

    def _seed(self, xy, lean):
        pan = -math.atan2(xy[1], xy[0] - .0388)
        return min(([pan, a, b, c, 0.] for a in (-.6, 0., .6) for b in (-.6, .2, 1.) for c in (.3, 1., 1.5)),
                   key=lambda q: self.k.ik([*xy, -self.deck + .04], lean, q)[1])

    def stroke_steps(self, start, end, press, lean, speed, follow=0.0, spacing=.03):
        """Joint waypoints for a straight fingertip stroke, solved with the arm's own model."""
        z = -self.deck; s, e = np.array(start, float), np.array(end, float)
        q, err = self.k.ik([*s, z + .04], lean[0], self._seed(s, lean[0]), 0.0)
        hover, worst = q, err
        n = max(2, math.ceil(np.linalg.norm(e - s) / spacing)); pts = []
        for i in range(n + 1):
            u = i / n; p = s + (e - s) * u
            pts.append(([*p, z - press], lean[0] + (lean[1] - lean[0]) * u))
        d = (e - s) / np.linalg.norm(e - s)
        pts.append(([*(e + d * follow), z + .045], lean[1]))
        path = []
        for p, l in pts:
            q, err = self.k.ik(p, l, q, 0.0); worst = max(worst, err); path.append(q)
        if worst > .006: raise ValueError(f"stroke out of reach by {worst * 1000:.0f} mm")
        return [*self._swing(hover, s, lean[0]),
                JobMove(waypoints=[JobWaypoint(at=self._j(x)) for x in path[:-1]], goal=self._j(path[-1]), max_joint_speed=speed)]

    def _swing(self, hover, xy, lean):
        """Travel to the start of a stroke over a raised point, clear of the board."""
        high, _ = self.k.ik([*xy, -self.deck + .13], lean, hover, 0.0)
        return [JobMove(goal=self._j(high), max_joint_speed=self.speed), JobMove(goal=self._j(hover), max_joint_speed=1.5)]

    def kick_steps(self, a=.20, b=.30, run=.03, follow=.06, press=.012):
        """Come down already moving, push, and lift off still moving, so the board coasts."""
        lean = lambda x: float(-.05 + .45 * np.clip((x - .205) / .12, 0, 1.1)); z = -self.deck
        points = [(a - run, z + .03), (a, z - press), (b, z - press), (b + follow, z + .045)]
        q, path = self._seed((points[0][0], 0), lean(points[0][0])), []
        for x, h in points:
            q, err = self.k.ik([x, 0, h], lean(x), q, 0.0); path.append(q)
            if err > .008: raise ValueError(f"kick out of reach by {err * 1000:.0f} mm")
        return [*self._swing(path[0], (points[0][0], 0.), lean(points[0][0])),
                JobMove(waypoints=[JobWaypoint(at=self._j(x)) for x in path[1:-1]], goal=self._j(path[-1]), max_joint_speed=2.5)]

    async def _run(self, steps, purpose):
        r = await self.arm.run_job(steps, purpose=purpose)
        ok = isinstance(r.phase, JobRunCompleted)
        return {"ok": ok, "detail": None if ok else str(r.phase)[:700]}

    async def _stroke(self, kw, joint_speed, purpose):
        kw = dict(kw); kw.pop("speed")
        return await self._run(self.stroke_steps(**kw, speed=joint_speed), purpose)

    async def nudge(self, length): return await self._stroke(nudge_stroke(length), .9, "Nudge the board forward")
    async def kick(self): return await self._run(self.kick_steps(), "Kick the board forward and coast")
    async def turn(self, half): return await self._stroke(pivot_stroke(half), 1.2, "Turn the board on the spot")
