"""The fast loop: follow a route by kicking when slow and carving with the arm's weight in between.

The same code drives the stand-alone sim and the real RUA server; both give it the board pose at 50 Hz
and take one joint goal back.
"""
import math

import numpy as np

from .skate import KICK, carve_pose, kick_poses

wrap = lambda a: math.remainder(a, 2 * math.pi)
SKATE_COURSES = {   # finish (x, y); cones; the scripted route an agent could have chosen
    "weave": ((7.4, 0.0), ((1.9, 0., .05), (4.1, 0., .05), (6.2, 0., .05)),
              ((1.0, .22), (1.9, .40), (3.0, .0), (4.1, -.40), (5.15, .0), (6.2, .40), (7.4, .15))),
}


def smooth(points, step=.03):
    """Catmull-Rom curve through the points."""
    P = np.array([2 * np.array(points[0]) - points[1], *points, 2 * np.array(points[-1]) - points[-2]], float); out = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1:i + 3]; n = max(2, int(np.linalg.norm(c - b) / step))
        for t in np.arange(n) / n:
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array([*out, P[-2]])


class Brain:
    LOOK, KAPPA_L, KAPPA_R = .55, .75, .95      # look-ahead (m); tightest carve each way (1/m) at full lean

    def __init__(self, kin, route, cones=(), kick_below=.24, **kick):
        self.c = {**KICK, **kick}; self.dn, self.up = kick_poses(kin, **kick)
        self.path, self.cones, self.slow = smooth(route), cones, kick_below
        self.mode, self.i, self.kicks, self.done, self.u, self.log, self.waited = "glide", 0, 0, False, 0., [], 0.

    def steer(self, p):
        """Pure pursuit: the curvature that brings the board onto the route one look-ahead from here."""
        d = np.hypot(*(self.path[self.i:self.i + 60] - p[:2]).T); self.i += int(d.argmin())
        far = self.path[self.i:]; j = int(np.argmax(np.hypot(*(far - p[:2]).T) > self.LOOK)) or len(far) - 1
        g = far[j]; a = wrap(math.atan2(g[1] - p[1], g[0] - p[0]) - p[2])
        k = 2 * math.sin(a) / max(self.LOOK, math.dist(g, p[:2])); return k, a

    def room(self, p, v):
        """Is the kicking side (right) free of cones for the length of a kick?"""
        c, s = math.cos(p[2]), math.sin(p[2])
        for x, y, r in self.cones:
            u, w = c * (x - p[0]) + s * (y - p[1]), -s * (x - p[0]) + c * (y - p[1])
            if -.35 - r < u < .35 + r + .5 and -.46 - r < w < .0: return False
        return True

    def step(self, pose, v, ref, t):
        """Returns (joint goal, pan speed limit)."""
        k, a = self.steer(pose); c = self.c
        if self.i >= len(self.path) - 4 or math.dist(pose[:2], self.path[-1]) < .15: self.done = True
        if self.mode == "glide":
            near_still = v < .05
            if not self.done and v < self.slow and (near_still or abs(k) < .45) and (self.room(pose, v) or near_still):
                self.mode = "wind"; self.kicks += 1; self.log.append((t, "kick"))
        if self.mode == "wind":
            g = self.up.copy(); g[0] = c["p0"] - .3
            if np.abs(ref - g).max() < .05: self.mode = "sweep"
            return g, 1.8
        if self.mode == "sweep":
            g = (self.dn if c["td"] < ref[0] < c["lo"] else self.up).copy(); g[0] = c["p1"]
            if ref[0] > c["lo"] + .35: self.mode = "glide"
            return g, c["vpan"]
        u = -k / (self.KAPPA_L if k > 0 else self.KAPPA_R)
        self.u = float(np.clip(0 if self.done else u, -1, 1)); return carve_pose(self.u), 1.6
