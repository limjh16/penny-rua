"""Offline only. Build a complete candidate in a private world before releasing its trace."""

import math
from dataclasses import asdict

import numpy as np

from .clearance import KEEP_OUT, UnsafeStroke
from .flow import FLOW, OPTIONS, PUSH, Stroke, ready, wrap
from .skate import Skater, kick_poses


def preview(sequence, board=FLOW):
    if not board.river or not sequence or any(pair not in OPTIONS for pair in sequence):
        raise ValueError("Select one or more photo-rig strokes")
    r = Skater(board)
    poses = kick_poses(r.k, deck=board.deck_top, **PUSH)
    trace, samples = [r.d.qpos.copy()], []
    height = 0.0
    start = r.d.time

    def frame(r):
        nonlocal height
        # Lowest point on each oriented cylinder, relative to floor.
        for g in r.wheels:
            z = abs(r.d.geom_xmat[g, 8])
            bottom = (
                r.d.geom_xpos[g, 2]
                - board.wheel_radius * math.sqrt(max(0.0, 1 - z * z))
                - board.wheel_width * z / 2
            )
            height = max(height, bottom)
        if r.d.time - start >= len(trace) * 0.02 - 1e-7:
            trace.append(r.d.qpos.copy())
            samples.append(
                {
                    "t": round(r.d.time - start, 4),
                    "joints_deg": np.rad2deg(r.d.qpos[r.qa]).round(3).tolist(),
                    "pose": r.pose().round(6).tolist(),
                    "phase": phase,
                }
            )

    r.on_frame = frame
    phase = "entry"
    ready(r)
    origin = r.pose()
    for side, carve in sequence:
        stroke = Stroke(poses, side, carve)
        for _ in range(650):
            phase = stroke.phase
            goal, limit, done = stroke.step(r.ref, r.speed())
            if done:
                break
            r.tick(goal, limit)
        else:
            raise UnsafeStroke("Stroke did not settle")
    phase = "recovery"
    ready(r)
    if r.scrapes or r.trips:
        raise UnsafeStroke(
            f"{r.scrapes} surface contacts, {r.trips} simulated tracking/load trips"
        )
    dx, dy, yaw = r.pose() - origin
    c, s = math.cos(origin[2]), math.sin(origin[2])
    bounds = np.minimum(r.guard.minimum, r.command_guard.minimum)
    report = {
        "forward_cm": round((c * dx + s * dy) * 100, 2),
        "left_cm": round((c * dy - s * dx) * 100, 2),
        "yaw_deg": round(math.degrees(wrap(yaw)), 2),
        "seconds": round(r.d.time - start, 2),
        "clearance_mm": dict(zip(KEEP_OUT, (bounds * 1000).round(2).tolist())),
        "wheel_lift_mm": round(1000 * height, 2),
        "mass_kg": round(float(r.m.body_mass.sum()), 4),
        "board": asdict(board),
        "push": PUSH,
        "samples": samples,
    }
    return report, r.m, np.array(trace)
