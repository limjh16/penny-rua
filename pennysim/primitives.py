"""The tools an agent gets: push(distance) and turn(angle). Built only from fingertip strokes.

Arm mounted at the tail, facing backwards. Every stroke starts and ends with the board at rest.
"""
import json
import math
from dataclasses import replace

import numpy as np

from .board import ROOT, Board
from .rig import Rig

MOUNT = Board(arm_x=-0.13, arm_yaw=math.pi)
CAL = ROOT / "results/calibration.json"
PUSH_START, PUSH_LEAN = 0.205, lambda x: -0.05 + 0.45 * np.clip((x - .205) / .12, 0, 1.1)
PIVOT_X = 0.254


def nudge_stroke(length):
    return dict(start=(PUSH_START, 0.), end=(PUSH_START + length, 0.), press=.008, speed=.25,
                lean=(float(PUSH_LEAN(PUSH_START)), float(PUSH_LEAN(PUSH_START + length))))


def kick_stroke(speed):
    return dict(start=(PUSH_START, 0.), end=(.315, 0.), press=.006, speed=speed, follow=.035,
                lean=(float(PUSH_LEAN(PUSH_START)), float(PUSH_LEAN(.315))))


def pivot_stroke(half):          # half > 0 sweeps to the arm's left: the board turns clockwise
    return dict(start=(PIVOT_X, -half), end=(PIVOT_X, half), press=.014, speed=.35, lean=(.07, .07))


class Primitives:
    def __init__(self, rig: Rig):
        self.rig, self.log = rig, []
        c = {k: np.array(v) for k, v in json.loads(CAL.read_text()).items()}
        self.nudge_len, self.nudge_dx, self.kick_v, self.kick_dx = c["nudge_in"], c["nudge_dx"], c["kick_in"], c["kick_dx"]
        self.piv_h, self.piv_yaw, self.piv_dx, self.piv_dy = c["pivot_in"], c["pivot_yaw"], c["pivot_dx"], c["pivot_dy"]
        self.MAX_NUDGE, self.MAX_KICK = float(self.nudge_dx.max()), float(self.kick_dx.max())
        self.MIN_KICK, self.MAX_TURN = float(self.kick_dx.min()), float(abs(self.piv_yaw).max())

    def nudge(self, metres):
        return self._do("nudge", metres, nudge_stroke(float(np.interp(metres, self.nudge_dx, self.nudge_len))))

    def kick(self, metres):
        return self._do("kick", metres, kick_stroke(float(np.interp(metres, self.kick_dx, self.kick_v))))

    def turn(self, radians):
        order = np.argsort(self.piv_yaw)
        half = float(np.interp(radians, self.piv_yaw[order], self.piv_h[order]))
        return self._do("turn", radians, pivot_stroke(half))

    def turn_shift(self, radians):
        order = np.argsort(self.piv_yaw)
        return (float(np.interp(radians, self.piv_yaw[order], self.piv_dx[order])),
                float(np.interp(radians, self.piv_yaw[order], self.piv_dy[order])))

    def _do(self, name, asked, kw):
        rep = self.rig.stroke(**kw, coast=2.0 if name == "kick" else .3)
        self.log.append((name, asked, rep))
        return rep
