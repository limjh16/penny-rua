"""Skating: side kicks that leave the board gliding, and carving by swinging the arm's weight out."""
import math

import mujoco
import numpy as np

from .board import Board
from .rig import Rig
from .clearance import Sweep

LOAD = np.array([245.0, 298.0, 328.0, 274.0, 265.0])    # reported load, percent per radian of lag
ACC, VMAX = 5.0, 2.5                     # RUA's SO-101 limits, per joint


class Skater(Rig):
    """Streams joint targets that respect RUA's speed and acceleration limits, at 50 Hz with servo delay."""
    DT, DELAY = .02, .04
    MARGIN = .2                          # our profile's static_margin_radians; RUA ships 0.1

    def __init__(self, b, kin=None, q0=None):
        self.trips = self.scrapes = 0; self.ref = np.zeros(5); self.refv = np.zeros(5); self.queue = []
        super().__init__(b, kin); self.deck = self.m.geom('deck').id
        self.surfaces = {self.deck}
        self.command_guard = None
        if b.river:
            self.command_guard = Sweep(self.m)
            self.command_guard.check([*self.q, 0.])
            self.surfaces.update(self.m.geom(n).id for n in ("river3", "adapter", "oak_d_pro_w"))
        self.ref = self.q.copy(); self.trips = 0

    def lean_angle(self):
        """Deck roll: positive leans the deck to its right."""
        w, i, j, k = self.d.qpos[3:7]; yaw = self.pose()[2]; up = np.array([2 * (i * k + w * j), 2 * (j * k - w * i)])
        return math.asin(np.clip(math.sin(yaw) * up[0] - math.cos(yaw) * up[1], -1, 1))

    def speed(self):
        yaw = self.pose()[2]; return float(self.d.qvel[0] * math.cos(yaw) + self.d.qvel[1] * math.sin(yaw))

    def tick(self, goal, vmax=VMAX, acc=ACC, dec=3.0):
        """One 50 Hz step toward goal, each joint on its own speed and acceleration limits.

        Braking is gentler than RUA's limit: the servo trails its command, and RUA trips if it trails too far."""
        goal = np.asarray(goal, float); err = goal - self.ref
        want = np.sign(err) * np.minimum(np.sqrt(2 * dec * np.abs(err)), vmax)
        want = np.where(np.abs(err) < 1e-3, 0, want)
        self.refv += np.clip(want - self.refv, -acc * self.DT, acc * self.DT); step = self.refv * self.DT
        over = np.abs(step) > np.abs(err); near = over & (np.abs(self.refv) < acc * self.DT * 2)
        self.ref = np.where(near, goal, self.ref + step); self.refv = np.where(near, 0, self.refv)
        self.apply(self.ref, self.refv)

    def apply(self, ref, v):
        if self.command_guard:
            self.command_guard.check([*ref, 0.])
        self.queue.append(ref.copy())
        target = self.queue.pop(0) if len(self.queue) > round(self.DELAY / self.DT) else self.queue[0]
        self.d.ctrl[self.act] = target
        for _ in range(round(self.DT / self.m.opt.timestep)):
            mujoco.mj_step(self.m, self.d)
            if self.guard:
                self.guard.check(self.d.qpos[self.guard.joints])
            if self.on_frame: self.on_frame(self)
        lag = np.abs(ref - self.d.qpos[self.qa]); self.maxlag = max(getattr(self, "maxlag", 0), float(lag.max()))
        # RUA's two rules (tracking lag, 80 % load) plus our own: the arm must not touch the deck.
        self.trips += bool((lag > self.MARGIN + .11 * np.abs(v)).any() or (lag * LOAD > 80).any())
        for c in self.d.contact[: self.d.ncon]:
            if self.surfaces.intersection(c.geom): self.scrapes += 1; break
        self.q = ref.copy()

    def at(self, goal, tol=.01): return bool(np.abs(np.asarray(goal) - self.ref).max() < tol)


# The skating setup: arm in the middle of the board, base turned 23 degrees to the right, trucks loosened.
MOUNT_YAW = .4
SKATE = Board(arm_x=0.0, arm_yaw=-MOUNT_YAW, truck_stiffness=3.0, cone_height=.12)
KICK = dict(reach=.324, press=.018, lean=.36, hover=.032, p0=-.05, td=.24, lo=1.19, p1=1.9, vpan=1.61)
CARVE = [0.0, 0.7, -0.9, 0.1, 0.0]       # arm stretched out, clear of the cones


def carve_pose(u):
    """u = -1 hangs the arm out to the left, +1 to the right, 0 straight ahead (balanced)."""
    q = np.array(CARVE); q[0] = np.clip(u * math.pi / 2 - MOUNT_YAW, -1.9, 1.9)
    return q


def kick_poses(k, deck=.10, **kw):
    c = {**KICK, **kw}
    def solve(z):
        return min((k.ik([.0388 + c["reach"], 0, z], c["lean"], [0, a, b, w, 0], 0.) for a in (-.6, 0., .6) for b in (-.6, .2, 1.)
                    for w in (.3, 1., 1.5)), key=lambda r: r[1])[0]
    return solve(-deck - c["press"]), solve(-deck + c["hover"])
