# Blended return between repeated strokes

The repeated forward primitive now begins returning the pan toward the next
planting side after the first third of its upward exit, while continuing to
lift. It arrives directly at the next near-up pose, removing the separate
far-hover stop and return phase. The planted push is unchanged. The recovery
is checked against the existing model and timed to the existing speed,
acceleration and jerk caps. A final standalone stroke retains its original
raised ending. This change has not been run on hardware.

---

# Latest tuning checkpoint

The current accepted stroke uses a planting point 50 mm inward toward the arm base and a bowl-shaped sweep. The first 55 percent of the sweep remains low; the remainder curves upward during the sweep. The descent remains vertical, the gripper remains closed, and the inward tilt and 80–124.12 degree pan arc are retained. Every phase retains the 2.5 rad/s cap. Linked three-stroke tests completed successfully.

See [hardware-state/README.md](hardware-state/README.md) for the current hardware capture. The following report preserves the earlier ten-stroke checkpoint before the inward shift and bowl-shaped exit.

---

# Working skateboard snapshot

Saved after the successful ten-sweep run. The final read-only observation reported holding, torque enabled, closed gripper, no fault and no active trip. Taking this snapshot sent no motion.

## What ran

The recent physical movements used penny-rua/stream_push.py. It imports the vehicle geometry and kinematics from penny-rua/pennysim, computes poses, and streams them at approximately 50 Hz through the Python SDK in rua/.venv to the real RUA server started by start-board. These were real arm movements. They were not simulation replays.

RUA's server, inverse kinematics, motor driver and existing tracking protections still execute the movement. We did not replace or rebuild the RUA controller.

## Working settings

| Setting | Saved value |
| --- | --- |
| Shoulder-pan sweep | 80° to 124.12° |
| Physical upper pan endpoint identified by the user | 125.12° |
| Margin inside that endpoint | 1° |
| Speed cap for descent, sweep, lift and return | 2.5 rad/s, approximately 143.2°/s |
| Acceleration and jerk limits | 5 rad/s² and 80 rad/s³ |
| Gripper | Closed |
| Finger direction | Approximately 9.7° inward toward the board |
| Nominal contact reach | 235 mm from the pan-axis reference used by the primitive |
| Planting path | Cartesian vertical descent from directly above the plant point |
| Return clearance adjustment | 20 mm above the earlier hover target |
| Final planting target Z | Approximately −149.26 mm relative to the arm base |
| Input update period | 20 ms |
| Floor guard | Disabled in the board-specific profile |

The actual planting joints are saved in penny-rua/contact_pose.json. These incorporate the observed contact pose and later depth adjustments. The older constants in board_push.py and linked_push.py alone do not reproduce the tuned contact target.

The loaded controller ceiling and the Python stroke cap both equal 2.5 rad/s. The actual speed can be lower because interpolation also respects acceleration and jerk constraints. Servo load is not a calibrated measurement of fingertip force. A completed job does not establish skateboard displacement.

## Files changed or added

| Location | Change |
| --- | --- |
| penny-rua/stream_push.py | Current working execution loop. Interactive pose streaming replaces settling at each contact goal. Includes vertical planting, 80°–124.12° sweep, calibrated contact position and uniform maximum speed caps. |
| penny-rua/contact_pose.json | Current planting joints and adjustment history. Earlier targets are retained in adjacent backup JSON files. |
| penny-rua/linked_push.py | Earlier batch primitive and shared parameters, including speed, reach, inward tilt and return clearance. Still imported by the current stream. |
| penny-rua/continuous_push.py | Attempted continuous waypoint implementation and shared pose/calibration helpers. The hardware test failed waypoint tracking. This is not the working execution entry point. |
| penny-rua/board_push.py | Initial discrete-step prototype and equipment-clearance helper used by the later scripts. |
| penny-rua/experiments/push_depth.py | Offline depth, load, lean and travel comparisons from the tuning work. |
| penny-rua/pennysim/board.py | Loads the project-specific model under board-config/so101/board-model. |
| board-config/so101/board-model/ | Copied robot assets. Updated shoulder-pan upper limit in the soft-gripper-camera URDF and MJCF, including the MJCF actuator control range. |
| board-config/so101/profiles/so101-common.toml | Disables the floor guard and selects the board-specific model manifest. |
| so101-setup/arms/5B90101464/calibration.json | Motor 1 maximum encoder endpoint changed from 3284 to 3546, corresponding to 125.12°. Other calibration values preserved. |
| .tools/huggingface/lerobot/calibration/robots/so_follower/so101_5B90101464.json | Synchronized local calibration mirror. |
| penny-rua/motor-endpoint/ | Small Rust utility using the existing rustypot dependency to back up, update and verify motor 1's upper endpoint with all torque off. Source and lockfile included, compiled output omitted. |
| penny-rua/pan-motor-settings.before-extension.json | Motor register backup before the endpoint update. |
| penny-rua/pan-motor-settings.after-extension.json | Readback confirming the endpoint update and unchanged sampled settings on all six motors. |
| penny-rua/physical-pan-limit.json | User-identified physical endpoint and the joint reading taken there. |
| penny-rua/snapshot-arm-state.json | Read-only arm observation at snapshot time. |

## Hardware and calibration change

Only motor 1's max_position_limit register was changed, from 3284 to 3546. The utility verified all six torque_enable registers were zero during the change, restored the EEPROM lock to its prior value, and compared the sampled registers before and after. Homing offset, joint signs, alignment offsets, other motor endpoints and sampled protections were preserved.

Both calibration files, the project URDF and the MJCF now agree on the measured upper pan endpoint. Calibration backups and motor register backups are included. Restoring an old calibration file alone will cause a mismatch with the updated motor register. Any rollback needs to restore matching motor, file and model settings.

## Earlier attempts

Discrete jobs stopped at floor contact because descent goals did not satisfy the position-settling requirement. A continuous waypoint attempt still failed its pass-through tracking check. Interactive streaming removed the waypoint completion gate while retaining RUA's joint, tracking and motor protections.

Several earlier attempts ended with Unable to confirm the arm is holding. Retrying later succeeded, but the underlying cause has not been diagnosed. Those interruptions should not be interpreted as completed strokes.

## Reproducing the working run

These commands move the real arm. The arm must already be enabled and holding with a closed gripper. The normal entry point expects a recognized start pose. Manual movement or a power cycle can require recovery first.

From the project root, with a supervising person clear of the mechanism and operating the kill switch, five strokes use the following command.

```bash
./dev rua/.venv/bin/python -u penny-rua/stream_push.py --live --count 5
```

The most recent successful ten-sweep run used the following Python invocation. The snapshot preserves this script's resume support, which verifies the pose has not changed between the initial observation and starting the stream.

```bash
./dev rua/.venv/bin/python -u - <<'RUN'
import sys, asyncio
sys.path.insert(0, "penny-rua")
from stream_push import *

async def main():
    async with RuaClient("http://127.0.0.1:8792") as client:
        assert (await client.state()).robot == "so101-5B90101464"
        state = await client.arm("arm").state()
        if state.mode != ArmMode.holding or state.fault or state.active_trip:
            raise RuntimeError("Arm is not ready")
        resume = state.measured_joints
    await stream_strokes(10, resume_start=resume)

asyncio.run(main())
RUN
```

## Snapshot scope

The ZIP contains the working project code, project model assets, board profiles, calibration files, motor backups, launch wrapper, dependency manifests and this report. SHA256SUMS.json records the original project-relative paths and content hashes. The archive was read back and checked against every hash.

This is a source, model and calibration snapshot. It excludes installed environments and toolchains, compiled binaries, API keys, videos, trace logs, datasets and unrelated simulation results. It is not a complete machine image.

The upstream rua checkout was clean when inspected. Its commit was 45d359c4540dd4cf2234f6a84bcf604a56111c4e. The separately existing rua-async worktree was not used for these movements. RUA source was not edited in this tuning session. The new endpoint utility depends on an existing rustypot checkout under .tools, so rebuilding it requires the project-local dependency cache or restoring that dependency.

Do not extract this snapshot over a live running controller or blindly replay motor register backups.
