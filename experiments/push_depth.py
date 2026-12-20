"""Offline approximation of the powered-tuck push. Run as experiments.push_depth."""
import mujoco
import numpy as np

from board_push import FLOW, HOME, HEIGHT, REACH, check, stroke
from pennysim.clearance import Sweep
from pennysim.skate import Skater


def trial(height, reach):
    r = Skater(FLOW)
    path = stroke(height, reach)
    check(r.m, HOME, 0., path)
    r.MARGIN = .1
    r.guard = Sweep(r.m)
    r.command_guard = None  # check() above covers the commanded path with jaw motion
    r.d.qpos[r.qa] = HOME
    r.d.qvel[:] = 0
    r.d.ctrl[r.act] = HOME
    r.ref = HOME.copy()
    r.queue.clear()
    forces, rolls = [], []
    lift = 0.
    wrench = np.zeros(6)

    def measure(r):
        nonlocal lift
        for g in r.wheels:
            z = abs(r.d.geom_xmat[g, 8])
            bottom = (r.d.geom_xpos[g, 2] - FLOW.wheel_radius*np.sqrt(max(0., 1-z*z))
                      - FLOW.wheel_width*z/2)
            lift = max(lift, bottom)
        if phase != 3:
            return
        normal = 0.
        for i, c in enumerate(r.d.contact):
            if r.floor in c.geom and any(g in r.guard.parts for g in c.geom):
                mujoco.mj_contactForce(r.m, r.d, i, wrench)
                normal += wrench[0]
        forces.append(normal)
        rolls.append(np.degrees(r.lean_angle()))

    for _ in range(30):
        r.apply(HOME, np.zeros(5))
    origin = r.pose()
    r.on_frame = measure
    for phase, (goal, speed, opening) in enumerate(path):
        start = r.ref.copy()
        delta = goal-start
        jaw = r.d.ctrl[-1]
        target = jaw if opening is None else 1.5*opening
        # Smooth joint interpolation with bounded speed and acceleration.
        span = max(abs(delta))
        n = int(np.ceil(max(1.875*span/speed, np.sqrt(6*span/5))/r.DT))
        for t in np.arange(1, n+1)/n:
            u = t**3*(10-15*t+6*t*t)
            r.d.ctrl[-1] = jaw + (target-jaw)*u
            r.ref = start + delta*u
            r.apply(r.ref, delta*30*t*t*(1-t)**2/(n*r.DT))
    for _ in range(25):
        r.apply(HOME, np.zeros(5))
    if r.trips or r.scrapes:
        raise RuntimeError((r.trips, r.scrapes))
    return np.mean(forces), np.mean(rolls), lift*1000, (r.pose()[0]-origin[0])*1000


if __name__ == "__main__":
    print("height_mm reach_mm mean_normal_N mean_roll_deg peak_wheel_lift_mm travel_mm")
    for h, reach in ((.013, .324), (.005, .324), (HEIGHT, REACH)):
        print(h*1000, reach*1000, *np.round(trial(h, reach), 3))

