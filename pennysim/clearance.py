"""Collision preflight for the photo rig. Distances are metres, joint angles radians."""

import mujoco
import numpy as np

# Includes tape, protruding lenses and estimated placement error. Model the AC adapter
# separately because it sticks out much farther than the tape. Never infer cable slack.
KEEP_OUT = {"oak_d_pro_w": 0.020, "river3": 0.025, "adapter": 0.025}
# Upper bound on distance from any joint axis to its downstream vertices (m).
# Link lengths from the XML, rounded up, including the camera and jaw.
RADII = np.array([0.60, 0.58, 0.44, 0.31, 0.24, 0.16])


class UnsafeStroke(ValueError):
    pass


class Sweep:
    """Check piecewise linear joint motion, including interiors of each segment.

    The board transform cancels because both obstacles and arm base ride on it.
    Each endpoint covers half the joint path length via the triangle inequality.
    Subdivide when that bound cannot certify the clearance.
    """

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.joints = [
            int(model.joint("arm_" + j).qposadr[0])
            for j in (
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll",
                "gripper",
            )
        ]
        self.parts = [
            g
            for g, b in enumerate(model.geom_bodyid)
            if model.body(b).name.startswith("arm_")
            and model.body(b).name != "arm_base_link"
        ]
        self.obstacles = [model.geom(name).id for name in KEEP_OUT]
        self.minimum = np.full(len(KEEP_OUT), np.inf)
        self.previous = None
        self.buffer = np.array(list(KEEP_OUT.values()))

    def distances(self, q):
        if not np.isfinite(q).all():
            raise UnsafeStroke("Non-finite joint pose")
        self.d.qpos[self.joints] = q
        mujoco.mj_fwdPosition(self.m, self.d)
        return np.array(
            [
                min(
                    mujoco.mj_geomDistance(self.m, self.d, o, g, 1.0, None)
                    for g in self.parts
                )
                for o in self.obstacles
            ]
        )

    def segment(self, a, b, da, db, depth=0):
        travel = RADII @ np.abs(b - a)
        lower = np.minimum(da, db) - 0.5 * travel
        if (lower >= self.buffer).all():
            self.minimum = np.minimum(self.minimum, lower)
            return
        if depth >= 12 or (np.minimum(da, db) < self.buffer).any():
            i = int(np.argmin(lower - self.buffer))
            raise UnsafeStroke(
                f"{list(KEEP_OUT)[i]} clearance cannot be certified at {b.round(3)}"
            )
        mid = (a + b) * 0.5
        dm = self.distances(mid)
        self.segment(a, mid, da, dm, depth + 1)
        self.segment(mid, b, dm, db, depth + 1)

    def check(self, q):
        q = np.asarray(q, float).copy()
        if q.shape != (6,) or not np.isfinite(q).all():
            raise UnsafeStroke("Expected six finite angles")
        # Accumulate arc length between exact queries. This certifies all the
        # intermediate frames too, even when the motion reverses between samples.
        if self.previous is None:
            self.previous = q
            self.dist = self.distances(q)
            self.arc = 0.0
            self.segment(q, q, self.dist, self.dist)
            return
        step = RADII @ np.abs(q - self.previous)
        if (
            self.arc + step <= 0.004
            and (self.dist - self.arc - step >= self.buffer).all()
        ):
            self.arc += step
            self.minimum = np.minimum(self.minimum, self.dist - self.arc)
        else:
            if self.arc:
                self.dist = self.distances(self.previous)
            end = self.distances(q)
            self.segment(self.previous, q, self.dist, end)
            self.dist, self.arc = end, 0.0
        self.previous = q
