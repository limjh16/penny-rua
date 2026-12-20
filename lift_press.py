import argparse, asyncio, json, time
import numpy as np, mujoco
from stream_push import *

PAN = np.array([.0388, 0.])
SWING_LEAN = 0.
CMD = Path('results/press-command.txt')
TRIP = .130
UP_Z = .010
NOSE_UP = np.array([.5758, -.1283, 1.3872, 0.])
SWING = np.array([.9882, -.5720, 1.3247, 0.])


def tilt(rot, inward_xy, angle):
    t = np.cross(np.r_[inward_xy, 0.], [0., 0., 1.]); w = np.empty(4); m = np.empty(9)
    mujoco.mju_axisAngle2Quat(w, t, angle); mujoco.mju_quat2Mat(m, w)
    return m.reshape(3, 3)@rot


async def main(a):
    k = Kinematics(); model = build(FLOW); log = []
    async with RuaClient("http://127.0.0.1:8792") as client:
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm"); s = await arm.state()
        if not a.live: print('planning only; state', s.mode, s.fault)
        elif s.mode != ArmMode.holding or s.fault or s.active_trip or s.active_command or s.interlocks or s.gripper_opening >= .04:
            raise RuntimeError(f"Arm not idle and healthy: {s.mode} {s.fault} {s.active_trip}")
        q0 = np.array(s.measured_joints); p0, R = k.fk(q0)
        out = p0[:2]-PAN; r0 = np.linalg.norm(out); out /= r0
        lean0 = float(np.arctan2(R[:2, 2]@out, -R[2, 2]))

        def solve(p, lean, seed, tol=.001):
            q, e = k.ik(np.array(p), lean, seed, 0.)
            if e > tol: raise RuntimeError(f"Unreachable {p}")
            return q
        path = []; q = q0; gap = Sweep(model); d0 = gap.distances(np.r_[q0, 0.])
        if (d0 < gap.buffer+.003).any():
            last = d0
            for r1 in np.linspace(r0, .262-PAN[0], 8)[1:]:
                q = solve([*(PAN+r1*out), p0[2]], lean0*(1-(r1-r0)/(.262-PAN[0]-r0)), q); dist = gap.distances(np.r_[q, 0.])
                if (dist < np.minimum(last, gap.buffer+.003)-1e-4).any(): raise RuntimeError("Moving out does not open the gap")
                last = dist
            path.append(("away_from_camera", q.copy())); p0 = k.fk(q)[0]; lean0 = 0.
            print("camera gap mm now", round(float(d0[0])*1000, 1), "after", round(float(last[0])*1000, 1))
        n_escape = len(path)
        if p0[2] < UP_Z-.01:
            for z in np.linspace(p0[2], UP_Z, 6)[1:]:
                q = solve([*p0[:2], z], lean0, q)
            path.append(("raise_vertical", q.copy()))
        nose_xy = np.array([a.x/1000, a.y/1000]); d = nose_xy-PAN; inward = d/np.linalg.norm(d); pan = np.arctan2(d[1], d[0])
        if abs(q0[0]+pan) > .3 or abs(q0[0]) > .3:
            arm_up = solve([*(PAN+inward*.235), UP_Z], SWING_LEAN, np.r_[-pan, SWING])[1:]
            path.append(("extend", np.r_[q0[0], arm_up]))
            q = np.r_[-pan, arm_up]; path.append(("swing_to_nose", q.copy()))
        else:
            q = np.r_[q0[0], NOSE_UP]
        up_xy = nose_xy+inward*(np.clip(nose_xy[0], .236, .262)-nose_xy[0]); lean_up = max(-.27, a.lean); up = solve([*up_xy, UP_Z], lean_up, q); path.append(("nose_raised", up))
        plant = up
        for u in np.linspace(0, 1, 8):
            plant = solve([*(up_xy+u*(nose_xy-up_xy)), UP_Z+u*(-.072-UP_Z)], lean_up+u*(a.lean-lean_up), plant)
        path.append(("hover", plant))
        check(model, path[n_escape-1][1] if n_escape else q0, s.gripper_opening, [(g, .5, None) for _, g in path[n_escape:]])
        bottom = plant.copy(); guard = Sweep(model); guard.check([*plant, 0.])
        for z in np.linspace(-.072, a.z/1000, 20):
            bottom = solve([*(nose_xy-inward*a.pull/1000), z], a.lean, bottom); guard.check([*bottom, 0.])
        tilted = solve([*(nose_xy-inward*a.pull/1000), a.z/1000], a.lean-.12, bottom); guard.check([*tilted, 0.])
        print("path ok", [n for n, _ in path], flush=True)
        if not a.live: return

        async with client.session(client="penny-lift-press", record=False):
            async with arm.interactive_job(max_joint_speed=.8) as job:
                async def send(p, rot):
                    w = np.empty(4); mujoco.mju_mat2Quat(w, rot.ravel())
                    await job.update(LivePose(position=[float(x) for x in p], orientation=QuaternionOrientation(
                        quaternion=[float(x) for x in (*w[1:], w[0])])))

                async def look(stage, show=True):
                    s = await arm.state(); m = np.array(s.measured_joints)
                    row = dict(t=time.time(), stage=stage, tip=list(s.tool.position), meas=m.tolist(),
                               cmd=list(s.commanded_joints), effort=list(s.measured_joint_efforts))
                    log.append(row)
                    if show: print(f"{stage:15s} tip_mm {np.round(np.array(row['tip'])*1000,1)} effort {row['effort']} "
                                   f"lift_err {row['cmd'][1]-m[1]:+.3f}", flush=True)
                    if s.fault or s.active_trip or s.mode not in (ArmMode.holding, ArmMode.moving):
                        raise RuntimeError(f"Stopped by controller: {s.mode} {s.fault} {s.active_trip}")
                    return row
                try:
                    st = StrokeStream(job, arm, model, q0)
                    for name, goal in path:
                        await st.move(goal, .7)
                        target, rot = k.fk(goal); fix = np.zeros(3)
                        for i in range(150):
                            await send(target+fix, rot); await asyncio.sleep(.02)
                            if i % 5 == 4:
                                e = target-np.array((await look(name, False))["tip"])
                                if np.linalg.norm(e) < .005: break
                                rad = np.r_[(target[:2]-PAN)/np.linalg.norm(target[:2]-PAN), 0.]
                                e = rad*(e@rad)+np.array([0., 0., e[2]])
                                fix = np.clip(fix+.25*e, -.012, .012); fix[:2] = rad[:2]*(fix[:2]@rad[:2])
                        row = await look(name)
                        if name == "nose_raised":
                            for _ in range(100): await send(target+fix, rot); await asyncio.sleep(DT)
                        if np.linalg.norm(target-np.array(row["tip"])) > .012:
                            raise RuntimeError(f"Did not arrive at {name}")
                    _, rot = k.fk(bottom); pull = 0.; corr = 0.
                    def straighten(row):
                        nonlocal corr
                        R = k.fk(np.array(row["meas"]))[1]
                        row["lean"] = float(np.arctan2(R[:2, 2]@inward, -R[2, 2]))
                        corr = float(np.clip(corr+.2*(a.lean-row["lean"]), -.12, .05))
                        return row["cmd"][1]-row["meas"][1]
                    z = -.072; stop = None; x0 = row["tip"][0]
                    i = 0; t0 = time.monotonic()
                    while z > a.z/1000 and not stop:
                        z = max(a.z/1000, z-.015*DT)
                        await send([*(nose_xy-inward*pull), z], tilt(rot, inward, corr)); await asyncio.sleep(DT); i += 1
                        if i % 5 == 0:
                            row = await look("press", i % 25 == 0)
                            want = x0-a.drag/1000*np.clip((-.088-z)/.040, 0, 1)
                            pull = float(np.clip(pull+.3*(row["tip"][0]-want), 0, a.pull/1000))
                            if straighten(row) > a.stop: stop = "lift tracking near limit"
                    print("BOTTOM", stop or "target depth", f"cmd z {z*1000:.0f} pull {pull*1000:.1f}", flush=True)
                    zt = z; i = 0; err = 0.; said = time.monotonic(); CMD.unlink(missing_ok=True)
                    while a.wait:
                        if z > zt: z = max(zt, z-.006*DT)
                        elif z < zt: z = min(zt, z+.015*DT)
                        if i % 5 == 0 and z > zt and err > TRIP-.015: zt = z; print('AT LIMIT: not going deeper', flush=True)
                        await send([*(nose_xy-inward*pull), z], tilt(rot, inward, corr)); await asyncio.sleep(DT); i += 1
                        if i % 5: continue
                        row = await look("PRESSED", False); err = straighten(row)
                        want = x0-a.drag/1000*np.clip((-.088-z)/.040, 0, 1)
                        pull = float(np.clip(pull+.1*(row["tip"][0]-want), 0, a.pull/1000))
                        if err > TRIP-.010:
                            z += .0012; zt = z
                        if CMD.exists():
                            words = CMD.read_text().split(); CMD.unlink(); print("COMMAND", words, flush=True)
                            if words and words[0] == "release": break
                            if len(words) == 2 and words[0] in ("down", "up"):
                                mm = min(abs(float(words[1])), 10.)/1000
                                zt = float(np.clip(zt-mm if words[0] == "down" else zt+mm, a.z/1000, -.072))
                            said = time.monotonic()-8
                        if time.monotonic()-said > 10:
                            said = time.monotonic()
                            print(f"PRESSED tip_mm {np.round(np.array(row['tip'])*1000,1)} effort {row['effort']} lag {err:.3f}/{TRIP:.3f} "
                                  f"cmd_z {z*1000:.0f} lean {np.degrees(row['lean']):.1f} pull {pull*1000:.1f}", flush=True)
                    for i in range(0 if a.wait else int(a.hold/DT)):
                        await send([*(nose_xy-inward*pull), z], tilt(rot, inward, corr)); await asyncio.sleep(DT)
                        if i % 5 == 0:
                            row = await look("HOLD", i % 50 == 0)
                            want = x0-a.drag/1000*np.clip((-.088-z)/.040, 0, 1)
                            pull = float(np.clip(pull+.1*(row["tip"][0]-want), 0, a.pull/1000))
                            err = straighten(row)
                            if err > TRIP-.010: z += .0012
                            elif err < a.stop-.015: z = max(a.z/1000, z-.0005)
                    st.q = solve([*(nose_xy-inward*pull), z], a.lean+corr, plant)
                    print(f'lean_deg {np.degrees(row["lean"]):.1f} lean_corr {np.degrees(corr):.1f} cmd_z {z*1000:.0f}')
                    await st.move(plant, .4, vertical=True)
                    await st.move(up, .5)
                    for _ in range(40): await send(*k.fk(up)); await asyncio.sleep(DT)
                    await asyncio.sleep(.2); await look("raised_again")
                    await job.hold()
                finally:
                    f = Path(f"results/lift-press-{int(time.time())}.json")
                    f.write_text(json.dumps(dict(args=vars(a), log=log))); print("saved", f, flush=True)
            s = await arm.state(); print("final", s.mode, s.fault, s.active_trip, np.round(np.array(s.tool.position)*1000, 1))


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--live", action="store_true"); p.add_argument("--z", type=float, default=-125.)
p.add_argument("--x", type=float, default=219.); p.add_argument("--y", type=float, default=12.)
p.add_argument("--lean", type=float, default=-.45); p.add_argument("--pull", type=float, default=10.)
p.add_argument("--hold", type=float, default=5.)
p.add_argument("--drag", type=float, default=0.)
p.add_argument("--wait", action="store_true"); p.add_argument("--stop", type=float, default=.086)
a = p.parse_args()
if not -145 <= a.z <= -75 or not 0 <= a.pull <= 40 or not 0 < a.hold <= 10: p.error("out of bounds")
asyncio.run(main(a))
