"""Interactive skateboard strokes, with no position-settling gate at contact."""
import argparse
import json
import time
import mujoco

from continuous_push import *
from hebbian_rua.client.contract.server_api import LivePose, QuaternionOrientation

DT = .02
RESET_SPEED = SPEED
LIFT_SPEED = SPEED
ARC_LIFT_START = .55  # remain planted through first 55 percent of sweep
SWEEP_START = math.radians(80)
SWEEP_END = 2.183756603524924 - math.radians(1)  # inside the measured physical stop


def bowl_plan(plant, far_up, model):
    k = Kinematics()
    start_position, rotation = k.fk(plant)
    end_height = k.fk(far_up)[0][2]
    radial = start_position[:2]-np.array([.0388,0.])
    lean = float(np.arctan2(np.dot(rotation[:2,2],radial/np.linalg.norm(radial)),
                            -rotation[2,2]))
    qs = []
    seed = plant.copy()
    guard = Sweep(model)
    for t in np.linspace(0,1,201):
        u = t**3*(10-15*t+6*t*t)
        pan = plant[0]+u*(far_up[0]-plant[0])
        floor_q = plant.copy()
        floor_q[0] = pan
        position, _ = k.fk(floor_q)
        lift = np.clip((u-ARC_LIFT_START)/(1-ARC_LIFT_START),0.,1.)
        lift = lift**3*(10-15*lift+6*lift*lift)
        position[2] = start_position[2]+lift*(end_height-start_position[2])
        seed, error = k.ik(position,lean,seed,float(plant[4]))
        if error > .0005:
            raise RuntimeError("Bowl path is unreachable")
        guard.check([*seed,0.])
        qs.append(seed.copy())
    qs = np.asarray(qs)
    # Bound sampled joint speed and acceleration of the curved path.
    velocity = np.gradient(qs,.005,axis=0)
    acceleration = np.gradient(velocity,.005,axis=0)
    duration = max(1., float(np.max(abs(velocity)))/SPEED,
                   np.sqrt(float(np.max(abs(acceleration)))/5.))
    return qs, duration


def split_bowl_timing(samples):
    split = int(np.argmin(abs(samples[:,0]-
        (samples[0,0]+ARC_LIFT_START*(samples[-1,0]-samples[0,0])))))
    exit_samples = samples[split:]
    t = np.linspace(0,1,201)
    u = t**3*(10-15*t+6*t*t)
    # Reparameterize the saved exit path, with zero speed at its ends.
    exit_samples = np.array([
        np.interp(u,np.linspace(0,1,len(exit_samples)),exit_samples[:,j])
        for j in range(5)]).T
    v = np.gradient(exit_samples,.005,axis=0)
    a = np.gradient(v,.005,axis=0)
    duration = max(.2,float(np.max(abs(v)))/SPEED,
                   np.sqrt(float(np.max(abs(a)))/5.))
    return samples[split].copy(), exit_samples, duration


class StrokeStream:
    def __init__(self, job, arm, model, q):
        self.job, self.arm, self.model = job, arm, model
        self.q = np.array(q, float)
        self.k = Kinematics()
        self.sent = 0

    async def move(self, goal, speed, vertical=False):
        a = self.q.copy()
        delta = goal-a
        start_position, _ = self.k.fk(a)
        end_position, end_rotation = self.k.fk(goal)
        span = float(np.max(abs(delta)))
        # Quintic interpolation bounds speed, acceleration and jerk.
        duration = max(.2, 1.875*span/speed,
                       np.sqrt(5.78*span/5.), (60*span/80.)**(1/3))
        n = int(np.ceil(duration/DT))
        start = time.monotonic()
        for i in range(n+1):
            t = i/n
            q = a+delta*(t**3*(10-15*t+6*t*t))
            p, rotation = self.k.fk(q)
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
            if self.sent % 10 == 0:
                state = await self.arm.state()
                if state.mode not in (ArmMode.holding, ArmMode.moving):
                    raise RuntimeError(f"Streaming stopped: {state.mode}, {state.fault}")
                if state.gripper_opening >= .04:
                    raise RuntimeError("Jaw is no longer closed")
            wait = start+(i+1)*DT-time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            elif wait < -.15:
                raise RuntimeError("Streaming input fell behind schedule")
        self.q = goal.copy()


    async def bowl(self, samples, duration):
        n = int(np.ceil(duration/DT))
        start = time.monotonic()
        for i in range(n+1):
            q = np.array([np.interp(i/n,np.linspace(0,1,len(samples)),samples[:,j])
                          for j in range(5)])
            position, rotation = self.k.fk(q)
            w = np.empty(4)
            mujoco.mju_mat2Quat(w,rotation.ravel())
            await self.job.update(LivePose(position=position.tolist(),
                orientation=QuaternionOrientation(
                    quaternion=[float(x) for x in (*w[1:],w[0])])))
            if i%10 == 0:
                state=await self.arm.state()
                if state.mode not in (ArmMode.holding,ArmMode.moving) or state.gripper_opening>=.04:
                    raise RuntimeError("Bowl stream interrupted")
            wait=start+(i+1)*DT-time.monotonic()
            if wait>0:
                await asyncio.sleep(wait)
            elif wait < -.15:
                raise RuntimeError("Bowl streaming input fell behind")
        self.q=samples[-1].copy()


async def stream_strokes(count, resume_start=None):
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
    far_up[0] = min(SWEEP_END, k.hi[0] - .005)
    far_plant = plant.copy()
    far_plant[0] = far_up[0]
    model = build(FLOW)
    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        assert (await client.state()).robot == "so101-5B90101464"
        arm = client.arm("arm")
        state = await arm.state()
        q = np.array(state.measured_joints)
        if state.mode != ArmMode.holding or state.gripper_opening >= .04:
            raise RuntimeError("Expected powered hold with closed gripper")
        starts = [HOME,near_up,far_up,plant,nominal,original_near,original_far]
        if resume_start is not None:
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
            # Lift on the current side before returning across the board.
            initial_up = near_up.copy()
            initial_up[0] = q[0]
            path.append((initial_up, LIFT_SPEED, None))
        for _ in range(count):
            path.extend([(near_up,RESET_SPEED,None), (plant,SPEED,None),
                         (far_plant,SPEED,None), (far_up,LIFT_SPEED,None)])
        check(model,q,state.gripper_opening,path)
        # Certify the vertical Cartesian descent through its joint-space IK samples.
        guard = Sweep(model)
        seed = near_up.copy()
        for u in np.linspace(0,1,101):
            position = raised_position + u*(contact_position-raised_position)
            seed, error = k.ik(position,lean,seed,float(plant[4]))
            if error > .0005:
                raise RuntimeError("Vertical descent is unreachable")
            guard.check([*seed,0.])

        bowl_samples, bowl_duration = bowl_plan(plant,far_up,model)
        push_end, exit_samples, exit_duration = split_bowl_timing(bowl_samples)
        span = float(np.max(abs(push_end-plant)))
        push_duration = max(.2,1.875*span/SPEED,np.sqrt(5.78*span/5.),(60*span/80.)**(1/3))
        print('Ground push seconds',round(push_duration,2),'upward exit seconds',round(exit_duration,2),flush=True)
        async with arm.interactive_job(max_joint_speed=SPEED) as job:
            streamer = StrokeStream(job,arm,model,q)
            for i,(goal,speed,_) in enumerate(path):
                if goal is far_plant:
                    await streamer.move(push_end,SPEED)
                    await streamer.bowl(exit_samples,exit_duration)
                elif goal is not far_up:
                    await streamer.move(goal,speed,vertical=(goal is plant))
                if i >= len(path)-4*count and (i-(len(path)-4*count))%4 == 3:
                    state = await arm.state()
                    if state.mode not in (ArmMode.holding,ArmMode.moving):
                        raise RuntimeError("Stroke ended with lost control")
                    print("Stroke lifted", (i-(len(path)-4*count))//4+1, flush=True)
            await job.hold()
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
