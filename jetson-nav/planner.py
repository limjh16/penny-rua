import heapq
import math
import time
from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class Config:
    resolution: float = 0.05
    width_m: float = 8.0
    length_m: float = 8.0
    robot_radius: float = 0.20
    safety_margin: float = 0.10
    obstacle_min_height: float = 0.05
    obstacle_max_height: float = 1.50
    obstacle_hold_s: float = 1.0
    ground_tolerance: float = 0.04
    ground_tolerance_growth: float = 0.006
    obstacle_min_vertical_span: float = 0.025
    allow_unknown: bool = False
    start_blind_radius: float = 0.35
    floor_mode: str = "auto"
    ignore_below_camera: bool = False
    camera_height: float = 0.15
    camera_pitch_deg: float = 0.0
    camera_roll_deg: float = 0.0


def configure(old, values):
    limits = {
        "robot_radius": (0.02, 1.0), "safety_margin": (0, 0.75),
        "obstacle_min_height": (0.02, 0.5), "obstacle_max_height": (0.2, 3.0),
        "obstacle_hold_s": (0, 5), "start_blind_radius": (0, 0.6),
        "ground_tolerance": (0.01, 0.12), "ground_tolerance_growth": (0, 0.03),
        "obstacle_min_vertical_span": (0, 0.15),
        "camera_height": (0.05, 2.0), "camera_pitch_deg": (-30, 30),
        "camera_roll_deg": (-30, 30),
    }
    if not isinstance(values, dict):
        raise ValueError("Expected a JSON object")
    for key, value in values.items():
        if key == "resolution":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (0.05, 0.10):
                raise ValueError("resolution must be 0.05 (5 cm) or 0.10 (10 cm)")
        elif key in limits:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
            lo, hi = limits[key]
            if not lo <= value <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
        elif key in ("allow_unknown", "ignore_below_camera"):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be boolean")
        elif key == "floor_mode":
            if value not in ("auto", "manual"):
                raise ValueError("floor_mode must be auto or manual")
        else:
            raise ValueError(f"Unknown setting: {key}")
    new = replace(old, **values)
    if new.obstacle_min_height >= new.obstacle_max_height:
        raise ValueError("Minimum obstacle height must be below maximum")
    return new


def estimate_floor(points, previous=None):
    p = points[np.isfinite(points).all(axis=1)]
    if len(p) < 4000:
        return None
    p = p[(p[:, 1] > 0.015) & (p[:, 1] < 2.5) &
          (p[:, 2] > 0.25) & (p[:, 2] < 5) & (np.abs(p[:, 0]) < 3)]
    if len(p) < 200:
        return None
    rng = np.random.default_rng(7)
    if len(p) > 3500:
        p = p[rng.choice(len(p), 3500, replace=False)]
    tolerance = np.minimum(0.06, 0.018 + 0.003*p[:, 2]**2)
    weights = 1 / (1 + 0.25*p[:, 2]**2)
    best, best_score, best_mask = 0, 0., None
    for iteration in range(120):
        if iteration == 0 and previous is not None:
            n, d = previous[:2]
        else:
            s = p[rng.choice(len(p), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            length = np.linalg.norm(n)
            if length < 1e-6:
                continue
            n /= length
            if n[1] > 0:
                n = -n
            if -n[1] < 0.85:
                continue
            d = -float(n @ s[0])
        if not 0.05 < d < 2.0:
            continue
        mask = np.abs(p @ n + d) < tolerance
        count = int(mask.sum())
        score = float(weights[mask].sum())
        if score > best_score:
            q = p[mask]
            if count < 150 or np.ptp(q[:, 0]) < 0.35 or np.ptp(q[:, 2]) < 0.45:
                continue
            best, best_score, best_mask = count, score, mask
    if best < max(150, len(p) * 0.12):
        return None
    q = p[best_mask]
    if np.ptp(q[:, 0]) < 0.35 or np.ptp(q[:, 2]) < 0.45:
        return None
    fit_weight = 1 / (0.02 + 0.003*q[:, 2]**2)
    a, b, c = np.linalg.lstsq(np.c_[q[:, 0], q[:, 2], np.ones(len(q))]*fit_weight[:, None],
                            q[:, 1]*fit_weight, rcond=None)[0]
    norm = math.sqrt(a*a + b*b + 1)
    n, d = np.array([a, -1., b]) / norm, float(c / norm)
    if -n[1] < 0.85 or not 0.05 < d < 2:
        return None
    residual = np.abs(q @ n + d)
    if np.median(residual) > 0.03:
        return None
    return n, d, float(best / len(p))


def floor_basis(normal):
    forward = np.array([0., 0., 1.]) - normal[2] * normal
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, normal)
    return right, forward


def classify_height(height, distance, config):
    band = np.minimum(0.20, config.ground_tolerance + config.ground_tolerance_growth*distance**2)
    ground = np.abs(height) <= band
    obstacle = (height >= np.maximum(config.obstacle_min_height, band+0.015)) & (height <= config.obstacle_max_height)
    return ground, obstacle


def astar(grid, start, goal, allow_unknown=False, resolution=0.1):
    h, w = grid.shape
    def valid(cell):
        x, z = cell
        return 0 <= x < w and 0 <= z < h
    def blocked(cell):
        value = grid[cell[1], cell[0]]
        return value in (2, 3) or (value == 0 and not allow_unknown)
    if not valid(start) or not valid(goal):
        return [], "outside_grid", 0
    if blocked(start):
        return [], "start_blocked" if grid[start[1], start[0]] else "start_unknown", 0
    if blocked(goal):
        return [], "goal_blocked" if grid[goal[1], goal[0]] else "goal_unknown", 0
    def heuristic(a):
        dx, dz = abs(a[0]-goal[0]), abs(a[1]-goal[1])
        return max(dx, dz) + (math.sqrt(2)-1)*min(dx, dz)
    clearance = cv2.distanceTransform((~np.isin(grid, [2, 3])).astype(np.uint8), cv2.DIST_L2, 3)
    queue, cost, parent = [(heuristic(start), 0., start)], {start: 0.}, {}
    steps = [(x, z) for x in (-1, 0, 1) for z in (-1, 0, 1) if x or z]
    while queue:
        _, distance, cell = heapq.heappop(queue)
        if distance > cost[cell]:
            continue
        if cell == goal:
            path = [cell]
            while path[-1] != start:
                path.append(parent[path[-1]])
            path.reverse()
            return path, "ready", distance*resolution
        for dx, dz in steps:
            nxt = cell[0]+dx, cell[1]+dz
            if not valid(nxt) or blocked(nxt):
                continue
            if dx and dz and (blocked((cell[0]+dx, cell[1])) or blocked((cell[0], cell[1]+dz))):
                continue
            weight = 4 if grid[nxt[1], nxt[0]] == 0 else 1
            penalty = 0.012 / max(resolution, float(clearance[nxt[1], nxt[0]])*resolution)
            new_cost = distance + math.hypot(dx, dz) * (weight+penalty)
            if new_cost < cost.get(nxt, math.inf):
                cost[nxt], parent[nxt] = new_cost, cell
                heapq.heappush(queue, (new_cost+heuristic(nxt), new_cost, nxt))
    return [], "no_path", 0


def explore_frontiers(grid, start, resolution=0.1, previous=None):
    h, w = grid.shape
    sx, sz = start
    if not (0 <= sx < w and 0 <= sz < h):
        return [], "outside_grid", 0., []
    walkable = (grid == 1) | (grid == 4)
    if not walkable[sz, sx]:
        return [], "start_unknown" if grid[sz, sx] == 0 else "start_blocked", 0., []
    clearance = cv2.distanceTransform((~np.isin(grid, [2, 3])).astype(np.uint8), cv2.DIST_L2, 3)
    costs = np.full((h, w), math.inf)
    costs[sz, sx] = 0.
    parents = {}
    queue = [(0., start)]
    steps = [(x, z) for x in (-1, 0, 1) for z in (-1, 0, 1) if x or z]
    while queue:
        cost, cell = heapq.heappop(queue)
        x, z = cell
        if cost > costs[z, x]:
            continue
        for dx, dz in steps:
            nx, nz = x+dx, z+dz
            if not (0 <= nx < w and 0 <= nz < h) or not walkable[nz, nx]:
                continue
            if dx and dz and (not walkable[z, nx] or not walkable[nz, x]):
                continue
            step_cost = math.hypot(dx, dz)*(1+0.012/max(resolution, float(clearance[nz, nx])*resolution))
            new = cost + step_cost
            if new < costs[nz, nx]:
                costs[nz, nx] = new
                parents[(nx, nz)] = cell
                heapq.heappush(queue, (new, (nx, nz)))
    unknown = (grid == 0).astype(np.uint8)
    gain_radius = max(1, round(.9/resolution))
    hole_radius = max(1, round(.2/resolution))
    padding = gain_radius
    window = (slice(padding, -padding), slice(padding, -padding))
    padded_unknown = np.pad(unknown, padding, constant_values=1)
    adjacent = cv2.dilate(padded_unknown, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8))[window] != 0
    local_unknown = cv2.boxFilter(padded_unknown.astype(np.float32), -1, (2*hole_radius+1,)*2, normalize=False,
                                  borderType=cv2.BORDER_CONSTANT)[window]*resolution**2
    zz, xx = np.indices(grid.shape)
    progress = np.hypot(xx-sx, zz-sz)*resolution
    candidate = (grid == 1) & adjacent & (local_unknown >= .04-1e-9) & np.isfinite(costs) & (progress >= .6)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    gain_cells = cv2.boxFilter(padded_unknown.astype(np.float32), -1, (2*gain_radius+1,)*2, normalize=False,
                              borderType=cv2.BORDER_CONSTANT)[window]
    clusters = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA]*resolution < .3-1e-9:
            continue
        zs, xs = np.where(labels == label)
        gain = gain_cells[zs, xs]*resolution**2
        scores = 2*gain + .75*np.minimum(progress[zs, xs], 2.5) - .25*costs[zs, xs]*resolution
        if previous is not None:
            near_previous = np.hypot(xs-previous[0], zs-previous[1])*resolution < .4
            scores += near_previous*.8
        best = int(np.argmax(scores))
        clusters.append({"cell": (int(xs[best]), int(zs[best])), "score": float(scores[best]),
                         "gain_m2": round(float(gain[best]), 2),
                         "cells": int(stats[label, cv2.CC_STAT_AREA])})
    if not clusters:
        return [], "no_reachable_frontier", 0., []
    clusters.sort(key=lambda v: v["score"], reverse=True)
    goal = clusters[0]["cell"]
    path = [goal]
    while path[-1] != start:
        path.append(parents[path[-1]])
    path.reverse()
    return path, "ready", float(costs[goal[1], goal[0]])*resolution, clusters


class Mapper:
    def __init__(self, config=None):
        self.config = config or Config()
        self.w = round(self.config.width_m / self.config.resolution)
        self.h = round(self.config.length_m / self.config.resolution)
        self.rng = np.random.default_rng(42)
        self.start = (0., 0.05)
        self.goal = None
        self.mode = "point"
        self.goal_id = None
        self.goal_received_at = None
        self.frontier_id = 0
        self.frame = 0
        self.config_version = 1
        self.reset()

    def reset(self):
        self.w = round(self.config.width_m / self.config.resolution)
        self.h = round(self.config.length_m / self.config.resolution)
        self.seen = np.full((self.h, self.w), -math.inf)
        self.grid = np.zeros((self.h, self.w), dtype=np.uint8)
        self.plane = None
        self.floor_fit_at = -math.inf
        self.floor_attempt_at = -math.inf
        self.updated_at = 0.
        self.updated_mono = -math.inf
        self.stats = {}
        self.frontiers = []
        self.active_frontier = None
        self.plan = self.empty_plan("waiting_camera")

    def empty_plan(self, status):
        return {"status": status, "path": [], "length_m": 0., "uses_unknown": False,
                "uses_blind_zone": False, "cost": 0., "subgoal": None,
                "frontier": None, "frontier_path": []}

    def set_config(self, values):
        self.config = configure(self.config, values)
        self.config_version += 1
        self.reset()

    def cell(self, x, z):
        return (math.floor((x+self.config.width_m/2)/self.config.resolution),
                math.floor(z/self.config.resolution))

    def xy(self, cell):
        return ((cell[0]+0.5)*self.config.resolution-self.config.width_m/2,
                (cell[1]+0.5)*self.config.resolution)

    def point(self, value):
        if not isinstance(value, dict) or set(value) != {"x", "z"}:
            raise ValueError("Use {x: metres right, z: metres forward}")
        x, z = value["x"], value["z"]
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in (x, z)):
            raise ValueError("Coordinates must be finite numbers")
        if not (-self.config.width_m/2 <= x < self.config.width_m/2 and 0 <= z < self.config.length_m):
            raise ValueError("Point is outside the grid")
        return float(x), float(z)

    def replan(self):
        self.frontiers = []
        if self.mode == "paused":
            self.plan = self.empty_plan("paused")
        elif time.monotonic()-self.updated_mono > 1.5:
            self.plan = self.empty_plan("camera_stale")
        elif self.plane is None:
            self.active_frontier = None
            self.plan = self.empty_plan("waiting_floor")
        elif self.goal is None and self.mode != "explore":
            self.plan = self.empty_plan("waiting_goal")
        else:
            exploring = self.mode == "explore" and self.goal is None
            if exploring:
                path, status, cost, clusters = explore_frontiers(self.grid, self.cell(*self.start),
                                                               self.config.resolution, self.active_frontier)
                self.frontiers = [{"point": self.xy(v["cell"]), "gain_m2": v["gain_m2"],
                                   "cells": v["cells"]} for v in clusters]
                target = self.xy(path[-1]) if path else None
                if path:
                    if self.active_frontier is None or math.dist(self.xy(self.active_frontier), target) > .4:
                        self.frontier_id += 1
                    self.active_frontier = path[-1]
                else:
                    self.active_frontier = None
            else:
                path, status, cost = astar(self.grid, self.cell(*self.start), self.cell(*self.goal),
                                           self.config.allow_unknown, self.config.resolution)
                target = self.goal
                self.frontiers = []
            world = [self.xy(p) for p in path]
            if world:
                world[0] = self.start
                if len(world) == 1 and target != self.start:
                    world.append(target)
                else:
                    world[-1] = target
            frontier_path = world if exploring else []
            if exploring and world:
                leg, distance = [world[0]], 0.
                for p in world[1:]:
                    step = math.dist(leg[-1], p)
                    if distance+step > 1.0 and len(leg) > 1:
                        break
                    leg.append(p)
                    distance += step
                world = leg
            length = sum(math.dist(a, b) for a, b in zip(world, world[1:]))
            self.plan = {"status": status, "path": world, "length_m": round(length, 3),
                         "cost": round(cost, 3),
                         "subgoal": world[-1] if world else None,
                         "frontier": target if exploring and world else None,
                         "frontier_path": frontier_path,
                         "uses_unknown": any(self.grid[z, x] == 0 for x, z in path),
                         "uses_blind_zone": any(self.grid[z, x] == 4 for x, z in path)}

    def update(self, points, captured_at=None):
        t0 = now = time.monotonic()
        c = self.config
        p = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0.15) & (p[:, 2] < 10)]
        point_budget = min(200000, round(50000*(.10/c.resolution)**2))
        if len(p) > point_budget:
            p = p[self.rng.choice(len(p), point_budget, replace=False)]
        if c.floor_mode == "manual" or c.ignore_below_camera:
            pitch, roll = np.radians([c.camera_pitch_deg, c.camera_roll_deg])
            n = np.array([math.sin(roll)*math.cos(pitch), -math.cos(roll)*math.cos(pitch), -math.sin(pitch)])
            self.plane = (n, c.camera_height, 1.)
            self.floor_fit_at = now
        else:
            self.floor_attempt_at = now
            fit = estimate_floor(p, previous=self.plane)
            if fit is not None:
                if self.plane is not None and (np.dot(fit[0], self.plane[0]) < 0.998 or abs(fit[1]-self.plane[1]) > 0.04):
                    self.seen[:] = -math.inf
                self.plane, self.floor_fit_at = fit, now
            else:
                self.plane = None
        if now-self.floor_fit_at > 3:
            self.plane = None
        self.frame += 1
        self.updated_at = captured_at or time.time()
        self.updated_mono = now
        if self.plane is None:
            self.grid[:] = 0
            self.stats = {"points": len(p), "floor": None}
            self.replan()
            return
        n, d, confidence = self.plane
        right, forward = floor_basis(n)
        x, z, height = p@right, p@forward, p@n+d
        good = (np.abs(x) < c.width_m/2) & (z > 0.15) & (z < c.length_m)
        x, z, height = x[good], z[good], height[good]
        ix = np.floor((x+c.width_m/2)/c.resolution).astype(int)
        iz = np.floor(z/c.resolution).astype(int)
        ground, obstacle = classify_height(height, z, c)
        if c.ignore_below_camera:
            obstacle = (height > d) & (height <= c.obstacle_max_height)
            ground = obstacle
        obstacle_ids = iz[obstacle]*self.w+ix[obstacle]
        obstacle_heights = height[obstacle]
        counts = np.bincount(obstacle_ids, minlength=self.w*self.h).reshape(self.h, self.w)
        potential = counts >= 3
        supported = np.zeros(self.h*self.w, bool)
        if len(obstacle_ids):
            order = np.lexsort((obstacle_heights, obstacle_ids))
            ids, begins, sizes = np.unique(obstacle_ids[order], return_index=True, return_counts=True)
            sorted_heights = obstacle_heights[order]
            low = sorted_heights[begins + ((sizes-1)*.1).astype(int)]
            high = sorted_heights[begins + ((sizes-1)*.9).astype(int)]
            supported[ids] = (high-low) >= c.obstacle_min_vertical_span
        occupied = potential & supported.reshape(self.h, self.w)
        uncertain = potential & ~occupied
        bins = max(360, math.ceil(math.pi*math.hypot(c.width_m/2, c.length_m)/c.resolution))
        angles = np.arctan2(x, z)
        angular_bin = np.clip(((angles+math.pi/2)/math.pi*bins).astype(int), 0, bins-1)
        distance = np.hypot(x, z)
        near = np.full(bins, math.inf)
        far = np.zeros(bins)
        solid_point = obstacle & potential[iz, ix]
        np.minimum.at(near, angular_bin[solid_point], distance[solid_point])
        np.maximum.at(far, angular_bin[ground], distance[ground])
        free = np.zeros((self.h, self.w), np.uint8)
        origin = self.cell(0, 0)
        for b in range(bins):
            end = min(near[b]-c.resolution, far[b]) if math.isfinite(near[b]) else far[b]
            if end <= 0.15:
                continue
            angle = (b+0.5)/bins*math.pi-math.pi/2
            endpoint = self.cell(math.sin(angle)*end, math.cos(angle)*end)
            cv2.line(free, origin, endpoint, 1, 1)
        self.seen[(free != 0) & ~occupied] = -math.inf
        self.seen[occupied] = now
        occupied = (now-self.seen) <= c.obstacle_hold_s
        occupied |= potential & supported.reshape(self.h, self.w)
        radius = math.ceil((c.robot_radius+c.safety_margin)/c.resolution-1e-9)
        yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
        kernel = (xx*xx+yy*yy <= radius*radius).astype(np.uint8)
        inflated = cv2.dilate(occupied.astype(np.uint8), kernel) != 0
        grid = np.zeros_like(free)
        grid[free != 0] = 1
        grid[uncertain] = 0
        zz, xx = np.indices(grid.shape)
        blind = ((xx+0.5)*c.resolution-c.width_m/2)**2 + ((zz+0.5)*c.resolution)**2 < c.start_blind_radius**2
        if not c.ignore_below_camera:
            grid[blind & (grid == 0) & ~uncertain] = 4
        grid[inflated], grid[occupied] = 3, 2
        self.grid = grid
        self.stats = {"points": len(p), "obstacle_cells": int(occupied.sum()),
                      "uncertain_depth_cells": int(uncertain.sum()),
                      "free_cells": int((grid == 1).sum()),
                      "floor": {"height_m": round(d, 3), "normal": n.tolist(),
                                "inlier_ratio": round(confidence, 3),
                                "fit_age_s": round(now-self.floor_fit_at, 2), "mode": c.floor_mode}}
        self.replan()
        self.stats["processing_ms"] = round((time.monotonic()-t0)*1000, 1)

    def snapshot(self):
        age = time.monotonic()-self.updated_mono
        plan = self.plan if age <= 1.5 else self.empty_plan("camera_stale" if self.frame else "waiting_camera")
        return {"frame": "camera_ground_local", "sequence": self.frame,
                "capture_age_s": round(max(0., time.time()-self.updated_at), 3) if self.updated_at else None,
                "planning_mode": "external_goal" if self.mode == "point" else self.mode,
                "timestamp": self.updated_at, "age_s": round(age, 2) if math.isfinite(age) else None,
                "stale": age > 1.5, "config_version": self.config_version,
                "config": asdict(self.config), "start": self.start, "goal": self.goal,
                "goal_id": self.goal_id, "goal_received_at": self.goal_received_at,
                "exploration": {"mode": self.mode, "enabled": self.mode == "explore",
                                "strategy": "reachable_local_frontiers", "coverage_scope": "current_camera_view",
                                "visited_space_tracking": False, "pose_connected": False,
                                "frontier_id": self.frontier_id, "frontiers": self.frontiers if age <= 1.5 else [],
                                "status": plan["status"], "next_subgoal": plan.get("subgoal"),
                                "selected_frontier": plan.get("frontier")},
                "grid": {"width": self.w, "height": self.h, "resolution": self.config.resolution,
                         "origin": [-self.config.width_m/2, 0], "cells": self.grid.ravel().tolist(),
                         "legend": {"0": "unknown", "1": "observed_free", "2": "obstacle",
                                    "3": "inflated_obstacle", "4": "assumed_clear_blind_zone"}},
                "plan": {**plan, "sequence": self.frame, "timestamp": self.updated_at,
                         "mode": "external_goal" if self.mode == "point" else self.mode,
                         "goal_id": self.goal_id, "goal_received_at": self.goal_received_at,
                         "valid_until": self.updated_at+1.5 if not self.frame == 0 else 0,
                         "frame": "camera_ground_local", "motion_connected": False}, "stats": self.stats}
