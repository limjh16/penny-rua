"""Drive the board through cones: look (noisy overhead pose), pick one primitive, repeat."""
import heapq
import math

import mujoco
import numpy as np

from .primitives import Primitives

wrap = lambda a: math.remainder(a, 2 * math.pi)
COURSES = {   # goal (x, y); cones (x, y, radius). Start is the origin, facing +X.
    "slalom": ((2.6, 0.0), ((.85, .0, .05), (1.75, .05, .05), (1.3, -.75, .05), (1.3, .75, .05))),
    "gauntlet": ((2.7, .35), ((.75, .12, .05), (1.25, -.45, .05), (1.45, .42, .05), (2.0, .0, .05), (2.2, .75, .05), (.8, -.75, .05))),
}


def plan(start, goal, cones, clearance=.40, cell=.05, box=(-.5, 3.4, -1.3, 1.3)):
    """A* on a grid; cost rises near cones. Returns a shortened list of points."""
    x0, x1, y0, y1 = box; nx, ny = int((x1 - x0) / cell), int((y1 - y0) / cell)
    X, Y = np.meshgrid(x0 + cell * np.arange(nx), y0 + cell * np.arange(ny), indexing="ij")
    gap = np.min([np.hypot(X - a, Y - b) - r for a, b, r in cones], 0) if cones else np.full_like(X, 9.)
    cost = 1 + 30 * np.clip(clearance - gap, 0, None) / clearance
    blocked = gap < .17
    idx = lambda p: (int(np.clip(round((p[0] - x0) / cell), 0, nx - 1)), int(np.clip(round((p[1] - y0) / cell), 0, ny - 1)))
    s, g = idx(start), idx(goal); best, prev, heap = {s: 0.}, {}, [(0., s)]
    while heap:
        _, c = heapq.heappop(heap)
        if c == g: break
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (c[0] + dx, c[1] + dy)
                if n == c or not (0 <= n[0] < nx and 0 <= n[1] < ny) or (blocked[n] and n != g): continue
                v = best[c] + math.hypot(dx, dy) * cost[n]
                if v < best.get(n, 1e9):
                    best[n], prev[n] = v, c
                    heapq.heappush(heap, (v + math.hypot(n[0] - g[0], n[1] - g[1]), n))
    if g not in best: return None
    path = [g]
    while path[-1] != s: path.append(prev[path[-1]])
    return [(x0 + cell * a, y0 + cell * b) for a, b in path[::-1]]


HALF_L, HALF_W = .28, .076


def field(goal, cones, cell=.05, box=(-.6, 3.4, -1.4, 1.4), clearance=.34):
    """Distance-to-goal from everywhere, with extra cost close to cones (Dijkstra)."""
    x0, x1, y0, y1 = box; nx, ny = round((x1 - x0) / cell) + 1, round((y1 - y0) / cell) + 1
    X, Y = np.meshgrid(x0 + cell * np.arange(nx), y0 + cell * np.arange(ny), indexing="ij")
    gap = np.min([np.hypot(X - a, Y - b) - r for a, b, r in cones], 0) if cones else np.full_like(X, 9.)
    cost = 1 + 4 * np.clip(clearance - gap, 0, None) / clearance + 50 * (gap < HALF_W + .03)
    V = np.full_like(X, 1e9); g = (round((goal[0] - x0) / cell), round((goal[1] - y0) / cell)); V[g] = 0.; heap = [(0., g)]
    while heap:
        v, c = heapq.heappop(heap)
        if v > V[c]: continue
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (c[0] + dx, c[1] + dy)
                if n == c or not (0 <= n[0] < nx and 0 <= n[1] < ny): continue
                w = v + cell * math.hypot(dx, dy) * cost[n]
                if w < V[n]: V[n] = w; heapq.heappush(heap, (w, n))
    return V, x0, y0, cell


def look_up(f, x, y):
    V, x0, y0, cell = f
    i, j = np.clip((x - x0) / cell, 0, V.shape[0] - 1.001), np.clip((y - y0) / cell, 0, V.shape[1] - 1.001)
    a, b = i.astype(int), j.astype(int); u, w = i - a, j - b
    out = np.hypot(np.clip(x0 - x, 0, None), 0) * 20
    return V[a, b] * (1 - u) * (1 - w) + V[a + 1, b] * u * (1 - w) + V[a, b + 1] * (1 - u) * w + V[a + 1, b + 1] * u * w + out


def clear(P, cones, margin=.035):
    """True where the board's outline (its nose and the arm's sweep included) misses every cone."""
    ok = np.ones(len(P), bool); c, s = np.cos(P[:, 2]), np.sin(P[:, 2])
    for a, b, r in cones:
        dx, dy = a - P[:, 0], b - P[:, 1]; u, v = c * dx + s * dy, -s * dx + c * dy
        ok &= np.hypot(np.clip(abs(u) - HALF_L, 0, None), np.clip(abs(v) - HALF_W, 0, None)) > r + margin
    return ok


def choose(pose, goal, cones, tools, f, reach=.10, depth=6, width=80):
    """Plan a few tool calls ahead on the board's outline and return the first one."""
    acts = [("turn", math.radians(a)) for a in (-30, -20, -10, 10, 20, 30)] + [("nudge", .07), ("nudge", tools.MAX_NUDGE)]
    if tools.MAX_KICK > tools.MAX_NUDGE + .02: acts.append(("kick", tools.MAX_KICK))
    moves = []
    for n, v in acts:
        dx, dy = tools.turn_shift(v) if n == "turn" else (v, 0.)
        moves.append((dx, dy, v if n == "turn" else 0.))
    M = np.array(moves); S = np.array([pose], float); first = np.full(1, -1); g = np.zeros(1); best = (1e9, None)
    for k in range(depth):
        P = np.repeat(S, len(M), 0); A = np.tile(np.arange(len(M)), len(S)); F = np.where(np.repeat(first, len(M)) < 0, A, np.repeat(first, len(M)))
        G = np.repeat(g, len(M)) + 1; c, s = np.cos(P[:, 2]), np.sin(P[:, 2]); ok = np.ones(len(P), bool)
        for u in (.5, 1.):
            N = np.c_[P[:, 0] + u * (c * M[A, 0] - s * M[A, 1]), P[:, 1] + u * (s * M[A, 0] + c * M[A, 1]), P[:, 2] + u * M[A, 2]]
            ok &= clear(N, cones)
        kick = np.array([a[0] == "kick" for a in acts])[A]               # a kick may coast further: keep the road clear
        ok &= ~kick | clear(np.c_[N[:, 0] + .10 * c, N[:, 1] + .10 * s, N[:, 2]], cones)
        N, F, G = N[ok], F[ok], G[ok]
        if not len(N): break
        dist = np.hypot(N[:, 0] - goal[0], N[:, 1] - goal[1]); done = dist < reach * .7
        ahead = look_up(f, N[:, 0] + .15 * np.cos(N[:, 2]), N[:, 1] + .15 * np.sin(N[:, 2])); here = look_up(f, N[:, 0], N[:, 1])
        h = here / tools.MAX_NUDGE + 3.0 * np.clip(1 - (here - ahead) / .15, 0, 2) * np.clip(dist / .2, 0, 1)
        total = np.where(done, G, G + h); i = int(total.argmin())
        if k == depth - 1 or done[i]:
            if total[i] < best[0]: best = (float(total[i]), int(F[i]))
        keep = np.argsort(total)[:width]; S, first, g = N[keep], F[keep], G[keep]
        if done[i]: break
    return None if best[1] is None else acts[best[1]]


def drive(rig, goal, cones, rng, *, steps=60, reach=.12, noise=(.01, .02), on_step=None):
    f = field(goal, cones); tools = Primitives(rig); hits = set(); m = rig.m
    cone = {m.geom(f"cone{i}").id: i for i in range(len(cones))}
    old = rig.on_frame
    def watch(r):
        for c in r.d.contact[: r.d.ncon]:
            for a, b in (c.geom, c.geom[::-1]):
                if a in cone and b != r.floor: hits.add(cone[a])
        if old: old(r)
    rig.on_frame = watch; t0 = rig.d.time; trips = stuck = 0; end = "out of steps"
    for n in range(steps):
        true = rig.pose()
        if math.dist(true[:2], goal) < reach: end = "reached"; break
        seen = true + rng.normal(0, [noise[0], noise[0], noise[1]])
        act = choose(seen, goal, cones, tools, f)
        if act is None:
            stuck += 1
            if stuck > 5: end = "no path"; break
            continue
        if on_step: on_step(n, *act)
        rep = getattr(tools, act[0])(act[1]); trips += rep.trip
        if rep.fell: end = "fell"; break
    return dict(end=end, steps=n, seconds=rig.d.time - t0, hits=len(hits), trips=trips,
                distance=float(math.dist(rig.pose()[:2], goal)), trip_tools=[a for a, _, r in tools.log if r.trip], lags=[(a, r.peak_lag) for a, _, r in tools.log],
                tools=[(a, round(v, 3)) for a, v, _ in tools.log])
