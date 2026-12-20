"""Stream skating motion to RUA as one live (interactive) job: RUA solves, limits and guards every target."""
import asyncio, json, math, os, time
from pathlib import Path

import mujoco
import numpy as np
from hebbian_rua.client.contract.server_api import LivePose, QuaternionOrientation

from pennysim.rig import Kinematics
from pennysim.skate import ACC, VMAX


class Stream:
    """Joint targets on RUA's own speed and acceleration limits, sent as tool poses a little ahead of time."""
    DT = .02

    def __init__(self, job, q, lead=.10):
        self.job, self.k, self.lead = job, Kinematics(), lead
        self.ref, self.v, self.t, self.sent = np.array(q, float), np.zeros(5), time.monotonic(), 0

    async def tick(self, goal, vmax=VMAX, dec=3.0):
        err = np.asarray(goal, float) - self.ref
        want = np.where(np.abs(err) < 1e-3, 0, np.sign(err) * np.minimum(np.sqrt(2 * dec * np.abs(err)), vmax))
        self.v += np.clip(want - self.v, -ACC * self.DT, ACC * self.DT); step = self.v * self.DT
        near = (np.abs(step) > np.abs(err)) & (np.abs(self.v) < ACC * self.DT * 2)
        self.ref = np.where(near, goal, self.ref + step); self.v = np.where(near, 0, self.v)
        ahead = np.clip(self.ref + self.v * self.lead, self.k.lo + .01, self.k.hi - .01)
        p, R = self.k.fk(ahead); w = np.zeros(4); mujoco.mju_mat2Quat(w, R.ravel())
        await self.job.update(LivePose(position=[float(x) for x in p], orientation=QuaternionOrientation(quaternion=[float(x) for x in (*w[1:], w[0])])))
        self.sent += 1; self.t += self.DT
        wait = self.t - time.monotonic()
        if wait > 0: await asyncio.sleep(wait)
        else: self.t = time.monotonic()
