import argparse, time
from stream_push import *


async def main(deg, speed):
    k = Kinematics(); model = build(FLOW); log = []
    async with RuaClient("http://127.0.0.1:8792") as client:
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm"); s = await arm.state()
        if s.mode != ArmMode.holding or s.fault or s.active_trip or s.active_command or s.interlocks:
            raise RuntimeError(f"Arm not idle and healthy: {s.mode} {s.fault} {s.active_trip}")
        q0 = np.array(s.commanded_joints)
        if np.max(abs(q0-np.array(s.measured_joints))) > .13: raise RuntimeError("Arm is far from its hold pose")
        goal = q0.copy(); goal[0] += math.radians(deg)
        if not k.lo[0]+.01 < goal[0] < k.hi[0]-.01: raise RuntimeError("Past the base joint's range")
        guard = Sweep(model); guard.check([*q0, 0.]); guard.check([*goal, 0.])

        async def look(stage):
            s = await arm.state(); m = np.array(s.measured_joints)
            log.append(dict(t=time.time(), stage=stage, state=s.model_dump(mode="json")))
            lag = float(np.max(abs(np.array(s.commanded_joints)-m)))
            print(f"{stage:8s} base_deg {np.degrees(m[0]):+.1f} (cmd {np.degrees(s.commanded_joints[0]):+.1f}) tip_mm "
                  f"{np.round(np.array(s.tool.position)*1000, 1)} effort {s.measured_joint_efforts} lag {lag:.3f} {s.mode} {s.fault} {s.active_trip}", flush=True)
            return lag
        await look("start")
        try:
            async with client.session(client="penny-swivel", record=False):
                async with arm.interactive_job(max_joint_speed=.8) as job:
                    st = StrokeStream(job, arm, model, q0); n = max(1, round(abs(deg)/5))
                    for i in range(1, n+1):
                        await st.move(q0+(goal-q0)*i/n, speed)
                        if await look("turning") > .11:
                            goal = st.q.copy(); print("STOPPED EARLY: close to the trip limit", flush=True); break
                    for _ in range(3):
                        await st.move(goal, speed); await asyncio.sleep(.1)
                    await look("arrived"); await job.hold()
            await asyncio.sleep(1)
        finally:
            await look("final")
            f = Path(f"results/swivel-{int(time.time())}.json"); f.write_text(json.dumps(dict(deg=deg, log=log), default=str)); print("saved", f)


p = argparse.ArgumentParser(description=__doc__); p.add_argument("deg", type=float); p.add_argument("--speed", type=float, default=.2)
a = p.parse_args()
if not 0 < abs(a.deg) <= 95 or not 0 < a.speed <= .5: p.error("out of bounds")
asyncio.run(main(a.deg, a.speed))
