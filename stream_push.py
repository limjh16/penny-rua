import argparse
import itertools
import json
import time
import mujoco

from continuous_push import *
from hebbian_rua.client.contract.server_api import LivePose, QuaternionOrientation

DT = .02
RESET_SPEED = SPEED
LIFT_SPEED = SPEED
ARC_LIFT_START = .55
SWEEP_START = math.radians(80)
SWEEP_END = 2.183756603524924 - math.radians(1)


SIDE_SIGN = {"left": np.ones(5), "right": np.array([-1., 1., 1., 1., -1.])}


class SideSweep(Sweep):
    def __init__(self, model, toward="left"):
        super().__init__(model)
        self.sign = np.r_[SIDE_SIGN[toward], 1.]

    def distances(self, q):
        return super().distances(np.asarray(q, float)*self.sign)


def sweep_shape(k, toward="left"):
    end, arc = min(SWEEP_END, k.hi[0]-.005), ARC_LIFT_START
    if toward == "right":
        push_end = SWEEP_START+arc*(end-SWEEP_START)
        end = min(end, -k.lo[0]-math.radians(1))
        arc = (push_end-SWEEP_START)/(end-SWEEP_START)
        if not 0 < arc < .95:
            raise RuntimeError("No room to lift after the mirrored push")
    return end, arc


def bowl_plan(plant, far_up, model, arc_start=ARC_LIFT_START, toward="left"):
    k = Kinematics()
    start_position, rotation = k.fk(plant)
    end_height = k.fk(far_up)[0][2]
    radial = start_position[:2]-np.array([.0388,0.])
    lean = float(np.arctan2(np.dot(rotation[:2,2],radial/np.linalg.norm(radial)),
                            -rotation[2,2]))
    qs = []
    seed = plant.copy()
    guard = SideSweep(model, toward)
    for t in np.linspace(0,1,201):
        u = t**3*(10-15*t+6*t*t)
        pan = plant[0]+u*(far_up[0]-plant[0])
        floor_q = plant.copy()
        floor_q[0] = pan
        position, _ = k.fk(floor_q)
        lift = np.clip((u-arc_start)/(1-arc_start),0.,1.)
        lift = lift**3*(10-15*lift+6*lift*lift)
        position[2] = start_position[2]+lift*(end_height-start_position[2])
        seed, error = k.ik(position,lean,seed,float(plant[4]))
        if error > .0005:
            raise RuntimeError("Bowl path is unreachable")
        guard.check([*seed,0.])
        qs.append(seed.copy())
    qs = np.asarray(qs)
    velocity = np.gradient(qs,.005,axis=0)
    acceleration = np.gradient(velocity,.005,axis=0)
    duration = max(1., float(np.max(abs(velocity)))/SPEED,
                   np.sqrt(float(np.max(abs(acceleration)))/5.))
    return qs, duration


def split_bowl_timing(samples, arc_start=ARC_LIFT_START):
    split = int(np.argmin(abs(samples[:,0]-
        (samples[0,0]+arc_start*(samples[-1,0]-samples[0,0])))))
    exit_samples = samples[split:]
    interval = 1/(len(exit_samples)-1)
    v = np.gradient(exit_samples,interval,axis=0)
    a = np.gradient(v,interval,axis=0)
    duration = max(.2,float(np.max(abs(v)))/SPEED,
                   np.sqrt(float(np.max(abs(a)))/5.))
    return samples[split].copy(), exit_samples, duration


def recovery_plan(exit_samples, near_up, model, toward="left"):
    samples = exit_samples.copy()
    k = Kinematics()
    heights = np.array([k.fk(q)[0][2] for q in samples])
    rise = heights[-1]-heights[0]
    if rise <= 1e-6:
        raise RuntimeError("Recovery requires an upward exit")
    lifted = np.clip((heights-heights[0])/rise, 0., 1.)
    u = np.clip((lifted-1/3)/(2/3), 0., 1.)
    blend = u**3*(10-15*u+6*u*u)
    samples[:,0] += blend*(near_up[0]-samples[:,0])
    samples[-1] = near_up
    guard = SideSweep(model, toward)
    for q in samples:
        guard.check([*q,0.])
    interval = 1/(len(samples)-1)
    velocity = np.gradient(samples, interval, axis=0)
    acceleration = np.gradient(velocity, interval, axis=0)
    jerk = np.gradient(acceleration, interval, axis=0)
    duration = max(.2, float(np.max(abs(velocity)))/RESET_SPEED,
                   np.sqrt(float(np.max(abs(acceleration)))/5.),
                   np.cbrt(float(np.max(abs(jerk)))/80.))
    return samples, float(duration)


def flowing_cycle(descent, plant, push_end, recovery, near_up, model, toward="left"):
    def by_length(points):
        points = np.asarray(points, float)
        points = points[np.r_[True, np.max(abs(np.diff(points, axis=0)), axis=1) > 1e-9]]
        s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        u = np.linspace(0., 1., 401)
        path = np.column_stack([np.interp(u*s[-1], s, points[:, j]) for j in range(5)])
        kernel = np.hanning(43)[1:-1]
        kernel /= kernel.sum()
        padded = np.vstack([2*path[0]-path[20:0:-1], path, 2*path[-1]-path[-2:-22:-1]])
        return np.column_stack([np.convolve(padded[:, j], kernel, "valid") for j in range(5)])

    phases = [by_length(p) for p in (np.vstack([near_up, descent]), [plant, push_end], recovery)]
    grid = np.linspace(0., 1., 401)

    def ease(t):
        t = np.clip(t, 0., 1.)
        return t**3*(10-15*t+6*t*t)

    def smooth(q, dt):
        half = max(1, int(round(.06/dt)))
        w = np.hanning(2*half+3)[1:-1]
        return sum(k*np.roll(q, i, axis=0) for i, k in zip(range(-half, half+1), w/w.sum()))

    def slowdown(q, dt):
        d, gap = [q], max(1, int(round(.01/dt)))
        for _ in range(3):
            d.append((np.roll(d[-1], -gap, axis=0)-np.roll(d[-1], gap, axis=0))/(2*gap*dt))
        v, a, j = (float(np.max(abs(x))) for x in d[1:])
        return max(v/SPEED, np.sqrt(a/5.), np.cbrt(j/80.))

    def alone(path):
        length = .5
        for _ in range(12):
            t = np.arange(-.3, length+.3, .005)
            t = np.r_[t, t[::-1]]
            q = np.column_stack([np.interp(ease(t/length), grid, path[:, j]) for j in range(5)])
            length = max(.2, length*slowdown(smooth(q, .005), .005))
        return length

    lengths = np.array([alone(p) for p in phases])
    best = None
    for share in np.linspace(0., .4, 17):
        overlap = share*np.minimum(lengths, np.roll(lengths, -1))
        period = float(np.sum(lengths-overlap))
        starts = np.r_[0., np.cumsum(lengths-overlap)[:-1]]
        n = int(np.ceil(period/.005))
        t = np.arange(n)*period/n
        q = np.tile(np.asarray(near_up, float), (n, 1))
        for path, start, length in zip(phases, starts, lengths):
            move = path-path[0]
            for lap in (0, -1):
                u = ease((t-start-lap*period)/length)
                q += np.column_stack([np.interp(u, grid, move[:, j]) for j in range(5)])
            q -= move[-1]
        q = smooth(q, period/n)
        duration = period*max(1., slowdown(q, period/n))
        if best is None or duration < best[1]:
            best = q, duration
    samples, duration = best
    guard = SideSweep(model, toward)
    for q in samples:
        guard.check([*q, 0.])
    return samples, float(duration*1.02)


class StrokeStream:
    def __init__(self, job, arm, model, q, toward="left"):
        self.sign = SIDE_SIGN[toward]
        self.job, self.arm, self.model = job, arm, model
        self.q = np.array(q, float)
        self.k = Kinematics()
        self.sent = 0
        self.reply, self.asked, self.next_check = None, 0., 0.

    def fk(self, q):
        return self.k.fk(np.asarray(q, float)*self.sign)

    async def move(self, goal, speed, vertical=False):
        a = self.q.copy()
        delta = goal-a
        start_position, _ = self.fk(a)
        end_position, end_rotation = self.fk(goal)
        span = float(np.max(abs(delta)))
        duration = max(.2, 1.875*span/speed,
                       np.sqrt(5.78*span/5.), (60*span/80.)**(1/3))
        n = int(np.ceil(duration/DT))
        due = time.monotonic()
        for i in range(n+1):
            t = i/n
            q = a+delta*(t**3*(10-15*t+6*t*t))
            p, rotation = self.fk(q)
            if vertical:
                p = start_position + (end_position-start_position)*(t**3*(10-15*t+6*t*t))
                rotation = end_rotation
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, rotation.ravel())
            await self.job.update(LivePose(
                position=p.tolist(),
                orientation=QuaternionOrientation(
                    quaternion=[float(x) for x in (*quaternion[1:], quaternion[0])])))
            self.sent += 1
            self.watch_arm()
            due = await self.pace(due+DT)
        self.q = goal.copy()


    async def bowl(self, samples, duration):
        n = int(np.ceil(duration/DT))
        due = time.monotonic()
        for i in range(n+1):
            q = np.array([np.interp(i/n,np.linspace(0,1,len(samples)),samples[:,j])
                          for j in range(5)])
            position, rotation = self.fk(q)
            w = np.empty(4)
            mujoco.mju_mat2Quat(w,rotation.ravel())
            await self.job.update(LivePose(position=position.tolist(),
                orientation=QuaternionOrientation(
                    quaternion=[float(x) for x in (*w[1:],w[0])])))
            self.watch_arm()
            due = await self.pace(due+DT)
        self.q=samples[-1].copy()


    def watch_arm(self):
        now = time.monotonic()
        if self.reply is None:
            if now >= self.next_check:
                self.reply, self.asked = asyncio.ensure_future(self.arm.state()), now
            return
        if not self.reply.done():
            if now-self.asked > 1.:
                self.reply.cancel()
                raise RuntimeError("No arm status for 1 s")
            return
        state, self.reply, self.next_check = self.reply.result(), None, now+.15
        if (state.mode not in (ArmMode.holding, ArmMode.moving) or state.fault
                or state.active_trip or state.gripper_opening >= .04):
            raise RuntimeError(f"Stroke interrupted: {state.mode} {state.fault} {state.active_trip}")

    async def pace(self, due):
        late = time.monotonic()-due
        if late > .4:
            raise RuntimeError(f"Stroke input stalled for {late:.2f} s")
        await asyncio.sleep(max(0., -late))
        return due+max(0., late)

    async def repeat_cycle(self, samples, duration, cycles=None):
        step = DT/duration
        progress, reported, sent = 0., 0, 0
        due = time.monotonic()
        try:
            while cycles is None or progress < cycles:
                phase = (progress % 1.)*len(samples)
                index = int(phase)
                q = samples[index % len(samples)]*(1-(phase-index)) + samples[(index+1) % len(samples)]*(phase-index)
                position, rotation = self.fk(q)
                quaternion = np.empty(4)
                mujoco.mju_mat2Quat(quaternion, rotation.ravel())
                await self.job.update(LivePose(position=position.tolist(),
                    orientation=QuaternionOrientation(
                        quaternion=[float(x) for x in (*quaternion[1:], quaternion[0])])))
                self.q = q.copy()
                self.sent += 1
                sent += 1
                self.watch_arm()
                if int(progress) > reported:
                    reported = int(progress)
                    print("Stroke lifted", reported, flush=True)
                ramp = min(1., sent*DT)
                if cycles is not None:
                    ramp = min(ramp, max(.03, (cycles-progress)*duration))
                progress += step*ramp*ramp*(3-2*ramp)
                due = await self.pace(due+DT)
            if cycles is not None:
                print("Stroke lifted", cycles, flush=True)
        finally:
            if self.reply is not None:
                self.reply.cancel()


async def stream_strokes(count, resume_start=None, guard_job=None, continuous=False, toward="left"):
    sign = SIDE_SIGN[toward]
    if continuous and (guard_job is None or count < 2):
        raise ValueError("Continuous strokes need a guard and count >= 2 to check the repeat")
    near_up, nominal, far_up = poses()
    calibration = json.loads(CALIBRATION.read_text())
    plant = np.array(calibration["plant_joints"])
    original_near, original_far = near_up.copy(), far_up.copy()
    k = Kinematics()
    plant[0] = SWEEP_START
    contact_position, contact_rotation = k.fk(plant)
    raised_position = contact_position.copy()
    raised_position[2] = k.fk(near_up)[0][2]
    outward = contact_position[:2] - np.array([.0388,0.])
    lean = float(np.arctan2(np.dot(contact_rotation[:2,2],outward/np.linalg.norm(outward)),
                            -contact_rotation[2,2]))
    near_up, error = k.ik(raised_position,lean,near_up,float(plant[4]))
    if error > .0005:
        raise RuntimeError("Unable to align directly above plant point")
    far_up = near_up.copy()
    far_up[0], arc_start = sweep_shape(k, toward)
    far_plant = plant.copy()
    far_plant[0] = far_up[0]
    model = build(FLOW)
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm")
        state = await arm.state()
        q = np.array(state.measured_joints)*sign
        if state.mode != ArmMode.holding or state.gripper_opening >= .04:
            raise RuntimeError("Expected powered hold with closed gripper")
        starts = [HOME,near_up,far_up,plant,nominal,original_near,original_far]
        if resume_start is not None:
            resume_start = np.array(resume_start)*sign
            if np.max(abs(q-np.array(resume_start))) > .03:
                raise RuntimeError("Interrupted pose changed before resume")
            starts.append(np.array(resume_start))
        if "previous_raised_joints" in calibration:
            starts.append(np.array(calibration["previous_raised_joints"]))
        if min(np.max(abs(q-p)) for p in starts) > .12:
            raise RuntimeError("Unexpected initial pose")
        path = []
        if np.max(abs(q-HOME)) < .06:
            path.append((np.r_[SWEEP_START,TUCK], SPEED, None))
        else:
            initial_up = near_up.copy()
            initial_up[0] = q[0]
            path.append((initial_up, LIFT_SPEED, None))
        for _ in range(count):
            path.extend([(near_up,RESET_SPEED,None), (plant,SPEED,None),
                         (far_plant,SPEED,None), (far_up,LIFT_SPEED,None)])
        check(model,q*sign,state.gripper_opening,[(g*sign,v,o) for g,v,o in path])
        guard = SideSweep(model, toward)
        seed = near_up.copy()
        descent_samples = [seed.copy()]
        for u in np.linspace(0,1,101):
            position = raised_position + u*(contact_position-raised_position)
            seed, error = k.ik(position,lean,seed,float(plant[4]))
            if error > .0005:
                raise RuntimeError("Vertical descent is unreachable")
            guard.check([*seed,0.])
            descent_samples.append(seed.copy())
        descent_samples[-1] = plant.copy()

        bowl_samples, bowl_duration = bowl_plan(plant,far_up,model,arc_start,toward)
        push_end, exit_samples, exit_duration = split_bowl_timing(bowl_samples,arc_start)
        recovery_samples, recovery_duration = recovery_plan(exit_samples, near_up, model, toward) if continuous or count > 1 else (None, None)
        if continuous:
            cycle_samples, cycle_duration = flowing_cycle(descent_samples, plant, push_end,
                                                          recovery_samples, near_up, model, toward)
            print("Continuous cycle seconds", round(cycle_duration, 2), "no stop between strokes", flush=True)
        span = float(np.max(abs(push_end-plant)))
        push_duration = max(.2,1.875*span/SPEED,np.sqrt(5.78*span/5.),(60*span/80.)**(1/3))
        print('Ground push seconds',round(push_duration,2),'upward exit seconds',round(exit_duration,2),flush=True)
        async with arm.interactive_job(max_joint_speed=SPEED) as job:
            async def produce():
                streamer = StrokeStream(job,arm,model,q,toward)
                if continuous:
                    for goal, speed, _ in path[:-4*count]:
                        await streamer.move(goal, speed)
                    if np.max(abs(streamer.q-near_up)) > 1e-6:
                        await streamer.move(near_up, RESET_SPEED)
                    await streamer.move(cycle_samples[0], RESET_SPEED)
                    await streamer.repeat_cycle(cycle_samples, cycle_duration)
                    return
                steps = itertools.chain(path, itertools.cycle(path[-4:])) if continuous else path
                for i,(goal,speed,_) in enumerate(steps):
                    if goal is far_plant:
                        await streamer.move(push_end,SPEED)
                        if continuous or i < len(path)-2:
                            await streamer.bowl(recovery_samples,recovery_duration)
                        else:
                            await streamer.bowl(exit_samples,exit_duration)
                    elif goal is not far_up:
                        if goal is not near_up or np.max(abs(streamer.q-goal)) > 1e-6:
                            await streamer.move(goal,speed,vertical=(goal is plant))
                    if i >= len(path)-4*count and (i-(len(path)-4*count))%4 == 3:
                        state = await arm.state()
                        if state.mode not in (ArmMode.holding,ArmMode.moving):
                            raise RuntimeError("Stroke ended with lost control")
                        print("Stroke lifted", (i-(len(path)-4*count))//4+1, flush=True)
                await job.hold()
            if guard_job is None:
                await produce()
            else:
                await guard_job(job, produce)
        result = await job.wait()
        print(result.phase,flush=True)
        for _ in range(40):
            state = await arm.state()
            if state.mode != ArmMode.moving:
                break
            await asyncio.sleep(.025)
        print("Final",state.mode,state.fault,state.active_trip,flush=True)
        if not isinstance(result.phase,JobRunCompleted):
            raise RuntimeError("Streaming job did not complete")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live",action="store_true")
    parser.add_argument("--count",type=int,default=1,choices=[1,2,3,4,5])
    args=parser.parse_args()
    if args.live:
        asyncio.run(stream_strokes(args.count))
    else:
        print("Use --live --count 1 for one supervised streaming stroke")
