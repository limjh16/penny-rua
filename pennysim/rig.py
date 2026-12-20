"""Run the board and arm: fingertip paths in the ARM frame (as RUA sees them), and measurements."""
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .board import ARM_XML, JOINTS, REST, Board, build


class Kinematics:
    """The arm alone with a fixed base: what RUA plans with. Position first, finger direction second."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(str(ARM_XML))
        self.d = mujoco.MjData(self.m)
        self.site = self.m.site("gripper_frame").id
        self.lo, self.hi = self.m.jnt_range[:5].T

    def fk(self, q):
        self.d.qpos[:5] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p, lean, q0, roll=None):
        """p: tip position. lean: radians the fingers lean outward from straight down.

        The fingers stay in the vertical plane through the pan axis, as on the real arm.
        Returns joints and the position error in metres.
        """
        pan_xy = np.array([0.0388, 0.0])
        out = np.array(p[:2]) - pan_xy
        out = out / max(np.linalg.norm(out), 1e-6)
        want = np.array([math.sin(lean) * out[0], math.sin(lean) * out[1], -math.cos(lean)])
        q = np.array(q0, float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(80):
            pos, mat = self.fk(q)
            ep = np.asarray(p) - pos
            er = np.cross(mat[:, 2], want)
            if np.linalg.norm(ep) < 3e-4 and np.linalg.norm(er) < .01:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            A = np.vstack([jp[:, :5], .05 * jr[:, :5], .002 * np.eye(5)])
            e = np.concatenate([ep, .05 * er, np.zeros(5)])
            if roll is not None:
                A = np.vstack([A, .05 * np.eye(5)[4]]); e = np.append(e, .05 * (roll - q[4]))
            q = np.clip(q + np.clip(np.linalg.lstsq(A, e, rcond=None)[0], -.2, .2), self.lo, self.hi)
        return q, float(np.linalg.norm(np.asarray(p) - self.fk(q)[0]))


@dataclass
class Report:
    dx: float; dy: float; yaw: float; coast_speed: float
    max_tilt: float; lifted: float; peak_load: float; peak_lag: float; trip: bool
    slip: float; fell: bool; ik_error: float; seconds: float


class Rig:
    MAX_JOINT_SPEED = 2.5          # RUA's SO-101 ceiling

    def __init__(self, b: Board = Board(), kin: Kinematics | None = None, model=None):
        self.b, self.m = b, model or build(b)
        self.d = mujoco.MjData(self.m)
        self.k = kin or Kinematics()
        self.qa = [int(self.m.joint("arm_" + j).qposadr[0]) for j in JOINTS]
        self.va = [int(self.m.joint("arm_" + j).dofadr[0]) for j in JOINTS]
        self.act = [int(self.m.actuator("arm_" + j).id) for j in JOINTS]
        self.tip = self.m.site("arm_gripper_frame").id
        self.wheels = {self.m.geom(f"wheel_{e}_{s}").id for e in ("front", "rear") for s in "lr"}
        self.floor = self.m.geom("floor").id
        self.q = np.deg2rad([65., -83., 76., 70., -106.]) if b.river else np.array(REST)
        self.on_frame = None
        self.d.qpos[self.qa] = self.q
        self.d.ctrl[self.act] = self.q
        from .clearance import Sweep
        self.guard = Sweep(self.m) if b.river else None
        if self.guard:
            self.guard.check(self.d.qpos[self.guard.joints])
        self.hold(.6)

    def pose(self):
        x, y = self.d.qpos[:2]
        w, i, j, k = self.d.qpos[3:7]
        return np.array([x, y, math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))])

    def tilt(self):
        w, i, j, k = self.d.qpos[3:7]
        return math.acos(np.clip(1 - 2 * (i * i + j * j), -1, 1))

    def _track(self, target):
        self.d.ctrl[self.act] = target
        mujoco.mj_step(self.m, self.d)
        if self.guard:
            self.guard.check(self.d.qpos[self.guard.joints])
        if self.on_frame:
            self.on_frame(self)
        lag = np.abs(target - self.d.qpos[self.qa])
        # RUA trips when lag exceeds commanded speed * 0.11 s + 0.1 rad.
        allowed = .1 + .11 * np.abs(target - self._last) / self.m.opt.timestep
        self._last = np.array(target)
        s = self.s
        s["lag"] = max(s["lag"], float(lag.max())); s["trip"] |= bool((lag > allowed).any())
        s["load"] = max(s["load"], float(np.abs(self.d.actuator_force[self.act]).max()) / self.b.torque_limit)
        s["tilt"] = max(s["tilt"], self.tilt())
        touching = set()
        for c in self.d.contact[: self.d.ncon]:
            if self.floor in c.geom:
                touching |= self.wheels & set(int(g) for g in c.geom)
        s["lift"] += (4 - len(touching)) > 1

    def hold(self, seconds):
        self._reset_stats() if not hasattr(self, "s") else None
        for _ in range(int(seconds / self.m.opt.timestep)):
            self._track(self.q)

    def _reset_stats(self):
        self._last = np.array(self.q)
        self.s_swung = getattr(self, 's_swung', False)
        self.s = dict(lag=0., trip=False, load=0., tilt=0., lift=0, ik=0.)

    def joints_to(self, q, speed=2.0):
        q0, q = self.q.copy(), np.asarray(q)
        T = max(.05, 1.6 * np.abs(q - q0).max() / speed)
        for i in range(n := int(T / self.m.opt.timestep)):
            u = (i + 1) / n
            self._track(q0 + (q - q0) * (3 * u * u - 2 * u ** 3))
        self.q = q.copy()

    def line(self, a, b, speed, lean_a, lean_b, ease=True, roll=0.0):
        """Straight fingertip path in the arm frame, solved every 10 mm like a waypoint job."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.linalg.norm(b - a) / .01) + 1)
        knots, q = [self.q.copy()], self.q
        for i in range(1, n + 1):
            u = i / n
            q, e = self.k.ik(a + (b - a) * u, lean_a + (lean_b - lean_a) * u, q, roll)
            self.s["ik"] = max(self.s["ik"], e)
            knots.append(q)
        knots = np.array(knots)
        T = np.linalg.norm(b - a) / speed
        T = max(T, 1.5 * np.abs(np.diff(knots, axis=0)).max() * n / self.MAX_JOINT_SPEED)
        steps = max(1, int(T / self.m.opt.timestep))
        for i in range(steps):
            u = (i + 1) / steps
            u = (3 * u * u - 2 * u ** 3) if ease else u
            x = u * n
            j = min(int(x), n - 1)
            self._track(knots[j] + (knots[j + 1] - knots[j]) * (x - j))
        self.q = knots[-1].copy()

    def path(self, points, leans, speed, roll=0.0, ramp=.2):
        """One continuous move through the points with smooth ends, like a RUA move with waypoints."""
        pts = [np.asarray(p, float) for p in points]
        q, knots, at, dist = self.q, [self.q.copy()], [0.], 0.
        for a, b, la, lb in zip(pts, pts[1:], leans, leans[1:]):
            seg = float(np.linalg.norm(b - a)); n = max(2, int(seg / .01) + 1)
            for i in range(1, n + 1):
                q, e = self.k.ik(a + (b - a) * i / n, la + (lb - la) * i / n, q, roll)
                self.s["ik"] = max(self.s["ik"], e)
                knots.append(q); at.append(dist + seg * i / n)
            dist += seg
        knots, at = np.array(knots), np.array(at)
        rate = (np.abs(np.diff(knots, axis=0)).max(1) / np.diff(at)).max()
        v = min(speed, self.MAX_JOINT_SPEED * .9 / rate)
        ramp = max(ramp, v * rate / 5.0)                # RUA's 5 rad/s^2
        if v * ramp > dist:
            ramp = math.sqrt(dist * rate / 5.0) if dist * rate / 5.0 > ramp * ramp else ramp
            v = dist / ramp
        T = dist / v + ramp
        dt = self.m.opt.timestep
        for i in range(1, int(T / dt) + 1):
            t = i * dt
            x = .5 * v * t * t / ramp if t < ramp else v * (t - ramp / 2) if t < T - ramp else dist - .5 * v * (T - t) ** 2 / ramp
            j = min(int(np.searchsorted(at, x, side="right")) - 1, len(at) - 2)
            self._track(knots[j] + (knots[j + 1] - knots[j]) * (x - at[j]) / (at[j + 1] - at[j]))
        self.q = knots[-1].copy()

    def floor_z(self):
        return -self.b.deck_top

    def stroke(self, start, end, *, press=.012, speed=.35, lean=(0., 0.), clearance=.04, coast=1.0, roll=0.0,
               follow=0.0, dwell=.25):
        """Reach over, press the closed fingertips on the floor, sweep start->end (arm-frame xy), lift, coast.

        follow > 0 lifts off while still moving (a kick, then coasting). Otherwise the fingertips
        stop and hold the board for dwell seconds before lifting (a precise nudge).
        """
        self._reset_stats()
        p0, t0 = self.pose(), self.d.time
        z = self.floor_z(); s, e = np.array(start, float), np.array(end, float)
        q, err = self.k.ik([*s, z + clearance], lean[0], self._seed(start, lean[0]), roll)
        self.s["ik"] = max(self.s["ik"], err)
        high, _ = self.k.ik([*s, z + .13], lean[0], q, roll)      # swing over high, then come down
        up = self.q.copy(); up[1] -= .25
        if self.s_swung: self.joints_to(up, 1.2)
        self.s_swung = True
        self.joints_to(high, 1.5); self.joints_to(q, 1.2)
        self.path([[*s, z + clearance], [*s, z - press]], [lean[0]] * 2, .15, roll)
        tip0 = self.d.site_xpos[self.tip][:2].copy()
        if follow:
            out = e + (e - s) / np.linalg.norm(e - s) * follow
            self.path([[*s, z - press], [*e, z - press], [*out, z + .035]], [lean[0], lean[1], lean[1]], speed, roll)
            slip = math.nan
        else:
            self.path([[*s, z - press], [*e, z - press]], lean, speed, roll)
            self.hold(dwell)
            slip = float(np.linalg.norm(self.d.site_xpos[self.tip][:2] - tip0))
            self.path([[*e, z - press], [*e, z + clearance]], [lean[1]] * 2, .25, roll)
        v = float(np.linalg.norm(self.d.qvel[:2]))
        self.hold(coast)
        p1 = self.pose(); c, s_ = math.cos(p0[2]), math.sin(p0[2]); d = p1 - p0; s = self.s
        return Report(c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1], math.remainder(d[2], 2 * math.pi), v, s["tilt"],
                      s["lift"] * self.m.opt.timestep, s["load"], s["lag"], s["trip"], slip, self.tilt() > .3, s["ik"],
                      self.d.time - t0)

    def _seed(self, xy, lean):
        pan = -math.atan2(xy[1], xy[0] - .0388)
        best = min(([pan, a, b_, c, 0.] for a in (-.6, 0., .6) for b_ in (-.6, .2, 1.) for c in (.3, 1., 1.5)),
                   key=lambda q: self.k.ik([*xy, self.floor_z() + .04], lean, q)[1])
        return best
