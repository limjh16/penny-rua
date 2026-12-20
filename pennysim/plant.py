"""MuJoCo board + arm behind RUA's simulator socket. RUA plans and runs the arm; this is the physics.

Writes the true board pose to <dir>/board.json (the demo's stand-in for an overhead camera) and
every state to a trace for rendering the video afterwards.
"""
import json
import os
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from hebbian_rua.simulator import PlantConnection, PlantDisconnected, SimState

from .board import JOINTS, REST
from .course import COURSES
from .primitives import MOUNT
from .rig import Rig
from .flow import FLOW, FLOW_COURSES
from .skate import SKATE

DELAY = 0.04                                  # the arm model's fitted command delay
SLOPE = [245.0, 298.0, 328.0, 274.0, 265.0]   # reported load, percent per radian of lead


def main(directory: Path, course: str, speed: float):
    goal, cones = (FLOW_COURSES[course][:2] if course in FLOW_COURSES else COURSES[course]) if course != "none" else ((9, 9), ())
    rig = Rig(replace({'skate': SKATE, 'flow': FLOW}.get(os.environ.get('BOARD'), MOUNT), obstacles=cones)); m, d = rig.m, rig.d
    ja, va, act = rig.qa, rig.va, rig.act
    grip_q, grip_a = int(m.joint("arm_gripper").qposadr[0]), m.actuator("arm_gripper").id
    gains = [(a, m.actuator_gainprm[a].copy(), m.actuator_biasprm[a].copy()) for a in [*act, grip_a]]
    target, pending, trace, stamps, hits, n = None, deque(), [], [], set(), 0
    cone = {m.geom(f"cone{i}").id: i for i in range(len(cones))}

    def state():
        q = [float(d.qpos[a]) for a in ja]
        load = [0.] * 5 if target is None else [min(100., s * abs(t - x)) for s, t, x in zip(SLOPE, target, q)]
        return SimState(positions=q, velocities=[float(d.qvel[a]) for a in va], efforts=load, gripper_angle=float(d.qpos[grip_q]))

    t_end = None
    try:
        with PlantConnection.connect(directory, "arm", timeout_seconds=60) as link:
            link.send_hello([*JOINTS, "gripper"], state())
            wall0, sim0 = time.monotonic(), d.time
            while True:
                step = link.read_step()
                if step.powered:
                    target = list(step.positions); pending.append((d.time + DELAY, step))
                else:
                    target = None; pending.clear()
                    for a, _, _ in gains: m.actuator_gainprm[a] = 0; m.actuator_biasprm[a] = 0
                for _ in range(max(1, round(step.seconds / m.opt.timestep))):
                    while pending and pending[0][0] <= d.time + 1e-9:
                        s = pending.popleft()[1]
                        for a, g, b in gains: m.actuator_gainprm[a] = g; m.actuator_biasprm[a] = b
                        d.ctrl[act] = s.positions
                        d.ctrl[grip_a] = d.qpos[grip_q] if s.gripper_angle is None else s.gripper_angle
                    mujoco.mj_step(m, d)
                    for c in d.contact[: d.ncon]:
                        for a, b in (c.geom, c.geom[::-1]):
                            if a in cone and b != rig.floor: hits.add(cone[a])
                n += 1
                if n % 2 == 0: trace.append(d.qpos.copy()); stamps.append(d.time)
                x, y, yaw = rig.pose()
                tmp = directory / "board.tmp"
                tmp.write_text(json.dumps(dict(x=float(x), y=float(y), yaw=float(yaw), v=float(np.linalg.norm(d.qvel[:2])),
                                               t=d.time, hits=sorted(hits), tilt=rig.tilt(), fwd=float(d.qvel[0] * np.cos(yaw) + d.qvel[1] * np.sin(yaw)), yawrate=float(d.qvel[5]))))
                os.replace(tmp, directory / "board.json")
                link.send_state(state())
                if (directory / "stop").exists(): break
    except (PlantDisconnected, BrokenPipeError, ConnectionResetError, TimeoutError) as e:
        print("plant link ended:", type(e).__name__, e)
    np.savez_compressed(directory / "trace.npz", qpos=np.array(trace), t=np.array(stamps))
    print("trace saved", len(trace), "hits", hits)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], 1.0)
