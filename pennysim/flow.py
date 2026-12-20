"""The skating primitive: wind up, plant the fingers, push, then glide with the arm hung out (carve) or tucked.

Stroke is a small state machine fed with the joint reference and board speed at 50 Hz. The stand-alone sim and
the live RUA stream run this same code.
"""
import itertools, json, math, os

import numpy as np

from .board import ROOT, Board, RiverRig
from .skate import kick_poses

FLOW = Board(length=.575, width=.145, arm_x=.085, wheelbase=.335, deck_top=.092, truck_stiffness=2., cone_height=.12, river=RiverRig())
PUSH = dict(reach=.324, press=.016, lean=.40, hover=.052, p0=.84, lo=1.50, vpan=1.70)
TUCK, OUT = np.array([-.82, 1.0, .18, 0.]), np.array([.7, -.9, .1, 0.])
UNTIL = float(os.environ.get("UNTIL", .035))       # begin the next windup once the glide has slowed to this (m/s)
TABLE = ROOT / f"results/river3_table_{UNTIL}.json"
FAST = 2.0
GAP = float(os.environ.get("GAP", .50))               # how far from a cone's centre to pass
STRETCH = float(os.environ.get("STRETCH", 1.0))      # first guess of stroke length against the table; about .75 through RUA


def ready(r):
    """Unfold beside the deck before crossing the camera. Also used for recovery."""
    for goal in ([r.ref[0], *TUCK], [0., *TUCK]):
        for _ in range(140):
            r.tick(goal, 1.2)
            if r.at(goal) and np.max(np.abs(r.refv)) < .02:
                break
        else:
            raise RuntimeError("Failed to reach tuck")
    for _ in range(12):
        r.tick(goal, 1.2)


class Stroke:
    """side +1 kicks on the right, -1 on the left. carve -1 (left) .. +1 (right) is where the arm hangs while gliding."""

    def __init__(self, poses, side, carve, until=UNTIL, **kw):
        self.dn, self.up = poses; self.c = {**PUSH, **kw}
        self.side, self.carve, self.until, self.phase, self.n = side, carve, until, "center", 0

    def glide_pose(self, ref):
        u = self.carve; arm = TUCK + (OUT - TUCK) * min(1, abs(u))
        pan = 1.57 * np.sign(u) if abs(u) > .1 else 0.
        if ref[0] * pan < 0 and abs(ref[0]) > .3: arm = TUCK                   # cross over tucked in
        return np.array([pan, *arm])

    def step(self, ref, v):
        """Returns (joint goal, speed limits, finished)."""
        c, s, p = self.c, self.side, self.side * ref[0]; self.n += 1; lim = np.array([FAST, 2.2, 2.2, 2.2, 2.2])
        if self.phase == "center":
            # Retract on the current side before crossing above the front camera.
            if not hasattr(self, "entry_pan"):
                self.entry_pan = ref[0]
            g = np.array([self.entry_pan, *TUCK])
            if np.max(np.abs(ref-g)) < .025:
                self.phase = "align"
            return g, lim, False
        if self.phase == "align":
            g = np.array([s*c["p0"], *TUCK])
            if np.max(np.abs(ref-g)) < .015: self.phase = "wind"
            return g, lim, False
        if self.phase == "wind":
            g = self.up.copy(); g[0] = s * c["p0"]
            if abs(ref[0] - g[0]) > .15: g[1:] = TUCK
            elif np.abs(ref - g).max() < .025: self.phase = "plant"
            return g, lim, False
        if self.phase == "plant":
            g = self.dn.copy(); g[0] = s * c["p0"]
            if np.abs(ref - g).max() < .015: self.phase = "push"
            return g, lim, False
        if self.phase == "push":
            g = (self.dn if p < c["lo"] else self.up).copy(); g[0] = s * 1.80; lim[0] = c["vpan"]
            if p > c["lo"] + .2: self.phase, self.n = "glide", 0
            return g, lim, False
        lim[0] = 1.6
        goal = self.glide_pose(ref)
        settled = np.max(np.abs(ref-goal)) < .04
        return goal, lim, (settled and self.n > 20 and v < self.until) or self.n > 220


OPTIONS = [(s, u) for s in (1, -1) for u in (-1., -.5, 0., .5, 1.)]
wrap = lambda a: math.remainder(a, 2 * math.pi)


def auto_route(pose, goal, cones, sides=None, gap=GAP):
    """Pick which side of each cone to pass, as a curve gentle enough to carve. sides: {cone index: "left"|"right"} to insist."""
    from .brain import smooth
    p = np.array(pose[:2]); g = np.array(goal); along = (g - p) / max(np.linalg.norm(g - p), 1e-6); left = np.array([-along[1], along[0]])
    ahead = sorted((float((np.array(c[:2]) - p) @ along), i) for i, c in enumerate(cones)); span = np.linalg.norm(g - p)
    ahead = [i for d, i in ahead if .25 < d < span and abs((np.array(cones[i][:2]) - p) @ left) < 1.0]
    nose = p + min(.4, span / 3) * np.array([math.cos(pose[2]), math.sin(pose[2])]); best = (1e9, None)
    for pick in itertools.product((1, -1), repeat=len(ahead)):
        if sides and any(sides.get(i, "left" if k > 0 else "right") != ("left" if k > 0 else "right") for i, k in zip(ahead, pick)): continue
        pts = [p, nose, *[np.array(cones[i][:2]) + k * gap * left for i, k in zip(ahead, pick)], g]
        pts = [q for n, q in enumerate(pts) if n == 0 or np.linalg.norm(q - pts[n - 1]) > .12]
        if len(pts) < 2: continue
        C = smooth(pts); d = np.diff(C, axis=0); ds = np.hypot(*d.T) + 1e-9; a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        w = 12; bend = np.abs(a[w:] - a[:-w]) / np.convolve(ds, np.ones(w), "valid")[:len(a) - w] if len(a) > w else np.zeros(1)
        near = min((np.hypot(*(C - np.array(c[:2])).T).min() for c in cones), default=9)
        score = ds.sum() + 6 * (np.clip(bend - .3, 0, None) ** 2).mean() * ds.sum() + 40 * max(0, .25 - near)
        if score < best[0]: best = (score, pts)
    return best[1]


class Planner:
    """Chooses the next stroke by chaining measured strokes a few ahead along the route."""

    def __init__(self, route, cones=(), depth=3):
        from .brain import smooth
        self.cones, self.depth = cones, depth; self.follow(route)
        T = json.loads(TABLE.read_text()); self.T = {q: [np.array(T[f"{q},{s},{u}"]) for s, u in OPTIONS] for q in (-1, 0, 1)}   # samples of (x, y, yaw), by where the arm was
        self.bend = {1: 0., -1: 0.}; self.stretch = STRETCH        # learned on the way: extra yaw per kick side, distance scale

    def follow(self, route):
        from .brain import smooth
        self.path, self.i = smooth(route), 0; self.arc = np.r_[0, np.cumsum(np.hypot(*np.diff(self.path, axis=0).T))]

    def clear(self, P, side, reach=.42, x0=-.15, x1=.41):
        """The deck, and the arm's sweep on the side it is working or hanging, both miss every cone."""
        ok = np.ones(len(P), bool); c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
        for a, b, r in self.cones:
            dx, dy = a - P[:, 0], b - P[:, 1]; u, w = c * dx + s * dy, -s * dx + c * dy
            ok &= np.hypot(np.clip(abs(u) - FLOW.length/2, 0, None), np.clip(abs(w) - FLOW.width/2, 0, None)) > r + .045
            pack = FLOW.river
            dx_pack = np.clip(abs(u-pack.x) - pack.size[0]/2, 0, None)
            dy_pack = np.clip(abs(w) - pack.size[1]/2, 0, None)
            ok &= np.hypot(dx_pack, dy_pack) > r + .045
            if side: ok &= ~((x0 - r < u) & (u < x1 + r) & (-side * w > 0) & (-side * w < reach + r))
        return ok

    def choose(self, pose, hung=0.):
        hang = lambda u: int(np.sign(u) * (abs(u) > .6)); H = np.array([hang(hung)])
        S, G, F = np.array([pose], float), np.zeros(1), np.full(1, -1)
        for k in range(self.depth):
            NS, NG, NF, NH = [], [], [], []
            for o, (side, u) in enumerate(OPTIONS):
                cost, c, s = G + 50 * ~self.clear(S, side), np.cos(S[:, 2]), np.sin(S[:, 2]); hangs = int(np.sign(u)) if abs(u) > .3 else 0; A = np.stack([self.T[int(h)][o] for h in H])
                for m in range(A.shape[1]):
                    x, y, a = A[:, m].T; w = (m + 1) / A.shape[1]
                    x, y, a = x * self.stretch, y + .5 * x * w * self.bend[side], a + w * self.bend[side]
                    P = np.c_[S[:, 0] + c * x - s * y, S[:, 1] + s * x + c * y, S[:, 2] + a]
                    cost += 50 * ~(self.clear(P, side) if m < 4 else self.clear(P, hangs, .47, -.12, .29))
                d = np.hypot(P[:, None, 0] - self.path[None, self.i:, 0], P[:, None, 1] - self.path[None, self.i:, 1]); j = d.argmin(1) + self.i
                off = d.min(1); t = self.path[np.minimum(j + 12, len(self.path) - 1)] - self.path[np.maximum(j - 3, 0)]
                ang = np.abs((np.arctan2(t[:, 1], t[:, 0]) - P[:, 2] + np.pi) % (2 * np.pi) - np.pi)
                NS.append(P); NG.append(cost + 8 * off ** 2 + .6 * ang ** 2 - 1.2 * (self.arc[j] - self.arc[self.i]) * (k == self.depth - 1)); NF.append(np.where(F < 0, o, F)); NH.append(np.full(len(S), hang(u)))
            S, G, F = np.concatenate(NS), np.concatenate(NG), np.concatenate(NF); H = np.concatenate(NH); q = np.argsort(G)[:60]; S, G, F, H = S[q], G[q], F[q], H[q]
        return OPTIONS[int(F[0])], float(G[0])

    def learn(self, before, after, hung, side, u):
        """Compare what the last stroke did with what the table said, and shift the table toward it."""
        h = int(np.sign(hung) * (abs(hung) > .6)); x, y, a = self.T[h][OPTIONS.index((side, u))][-1]
        self.bend[side] += .5 * float(np.clip(wrap(after[2] - before[2]) - a - self.bend[side], -.3, .3))
        self.stretch += .3 * float(np.clip(math.dist(after[:2], before[:2]) / max(x, .025) - self.stretch, -.4, .4))

    def track(self, pose): self.i += int(np.hypot(*(self.path[self.i:self.i + 50] - pose[:2]).T).argmin())


FLOW_COURSES = {    # finish, cones, route (what an agent picks: a few points to skate through)
    "flow": ((6.6, 0.0), ((1.9, 0., .05), (4.9, 0., .05)), ((.9, .17), (1.9, .34), (3.4, .0), (4.9, -.34), (6.6, -.1))),
    # the course skated live through RUA, and a variant with a wider gap between cones 2 and 3
    "park": ((7.4, .3), ((2.3, .05, .05), (4.0, .55, .05), (4.3, -.45, .05), (5.9, .25, .05)), None),
    "park_wide": ((7.9, .0), ((2.3, .05, .05), (4.1, .80, .05), (4.3, -.62, .05), (6.2, .20, .05)), None),
}


class Skate:
    """Skate to a goal on its own: choose the line, the strokes and the leans, and re-plan after every stroke.

    Call step() at 50 Hz with the arm reference, board pose and speed. end is None until it is "finished" or "stuck".
    """

    def __init__(self, kin, goal, cones, sides=None, depth=4):
        self.poses = kick_poses(kin, deck=FLOW.deck_top, **{k: PUSH[k] for k in ("reach", "press", "lean", "hover")})
        self.goal, self.cones, self.sides = np.array(goal, float), cones, sides or {}
        self.plan = Planner(((0, 0), goal), cones, depth); self.s, self.hung, self.log, self.end, self.bad = None, 0., [], None, 0

    def step(self, ref, pose, v, t):
        if self.s is not None:
            g, lim, over = self.s.step(ref, v)
            if not over: return g, lim
            self.plan.learn(self.start, pose, self.hung, self.s.side, self.s.carve); self.hung = self.s.carve
        self.start = np.array(pose); left = math.dist(pose[:2], self.goal)
        if left < .30 or (left < .7 and abs(wrap(math.atan2(*(self.goal - pose[:2])[::-1]) - pose[2])) > 1.2): self.end = "finished"
        self.near = min(getattr(self, "near", left), left)
        if left > self.near + .8: self.end = self.end or "moving away from the goal: the board is not turning enough (loosen the trucks?)"
        route = auto_route(pose, self.goal, self.cones, self.sides)
        if route is None: self.end = self.end or "stuck"; route = [pose[:2], self.goal]
        self.plan.follow(route); (side, u), cost = self.plan.choose(pose, self.hung)
        self.bad = self.bad + 1 if cost > 45 else 0
        if self.bad >= 3 or len(self.log) > 120: self.end = self.end or "stuck"
        self.s = Stroke(self.poses, side, u)
        self.log.append(dict(t=round(t, 2), side=side, carve=u, pose=[round(float(x), 3) for x in pose], cost=round(cost, 2), line=[[round(float(x), 2) for x in q] for q in route]))
        return self.s.step(ref, v)[:2]
