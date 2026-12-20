# Ground-supported rear-wheel pivot investigation

Investigation checkpoint: 2026-12-20. No robot motion, torque commands, motor-register changes, service restarts or installations were performed.

## Task and frame

Develop repeatable forward and turning primitives on the Jetson. User confirmed that the OAK-D camera is the front. Desired turn: plant the closed gripper on the floor, unload and lift both front wheels, yaw about the rear wheels, lower the nose, then recover. Investigate before physical execution.

Use board X toward the OAK, Y left, Z up. Positive yaw means left viewed from above. Define pivot quality using rear-axle midpoint displacement; the deck centre necessarily translates along an arc even during a perfect rear-axle pivot. Log both.

## Sources inspected

- Original Codex thread: Penny RUA · EcoFlow RIVER 3 simulation and strokes, 01a2916b-52a0-7521-ba27-ce36cab012db. Its model is provisional: Decathlon board, battery behind arm, OAK at the front, wrist camera separate. It records a prior front-camera collision and unknown subsequent mount changes. Historical simulated clearance cannot certify the current rig.
- README.md, WORKING_STATE.md and hardware-state/README.md.
- stream_push.py: tuned physical forward stroke, with vertical planting, bowl-shaped exit and closed gripper. Prior successful jobs did not measure board displacement or contact force.
- pennysim/board.py and flow.py: photo-rig model FLOW, not the bare-board Board() defaults.
- pennysim/primitives.py: historical turn uses MOUNT with arm_x=-0.13 and arm_yaw=pi, unlike FLOW with arm_x=+0.085 and zero yaw. Do not reuse its calibration as the new turning primitive.
- pennysim/rig.py: existing lifted statistic counts any two or more wheels losing contact. It cannot distinguish intended front-wheel lift from sideways tipping or rear-wheel lift.
- pennysim/clearance.py and trials.py: reusable swept geometry checks and wheel-bottom calculation.
- /home/bb/jetson-nav/RUA_EXECUTION.md: OAK service provides local routes and obstacles, not motion execution or calibrated board odometry.

## Jetson runtime findings

Code is in /home/bb/penny-rua, at inspected commit 414c150. Sibling RUA source exists at /home/bb/rua. /dev/ttyACM0 exists; this alone does not establish arm identity or calibration.

No listener on 8792 and no RUA arm server process were found. Camera/navigation ports 8080, 8082 and 8765 were listening; leave those services undisturbed.

System Python has numpy but not mujoco or hebbian_rua. The Mac deployment paths /home/bb/board-config, /home/bb/so101-setup, /home/bb/dev and rua/.venv were absent. Saved model/calibration/profile assets exist under penny-rua/hardware-state. Its saved dev wrapper contains Mac compiler paths. Physical execution and simulation are not yet turnkey on this Jetson. No simulation was run during this checkpoint.

## Mechanical screening

The mechanism is plausible, but available force, support stability and reach must be established for the present mounting.

For a first static screen, take moments about the line joining the rear ground contacts. Let x_c be the combined centre-of-mass distance ahead of that line, x_p the fingertip ground-contact distance ahead, and W=Mg. For a predominantly vertical tip reaction at lift onset:

    F_tip_z * x_p = W * x_c
    N_rear_total = W - F_tip_z

Both reactions must stay positive. This simplified screen omits acceleration, suspension compliance, rolling resistance and horizontal reaction effects. It is not a servo-force estimate. Use the actual rear ground-contact line and world coordinates in the full model.

A plant ahead of the rear axle and ahead of the combined centre of mass provides lift leverage. Moving it farther forward reduces required vertical force but may increase arm joint moments and camera-clearance problems. A side plant introduces a roll moment: the COM projection must remain inside the triangle formed by both rear contacts and the tip. Check each rear-wheel normal force separately; total rear load is insufficient.

The rear wheels rotate independently, so opposite rolling directions can accommodate yaw about their midpoint in the ideal aligned-wheel case. Truck deflection, contact-patch torsion, bearing drag and wheel friction can still resist or move the pivot. Do not lock the rear axle or board in simulation to force a turn.

Once the nose lifts and yaws, a stuck fingertip has a fixed world contact. Its target in arm coordinates must change with the board pose. Replaying a flat-board shoulder-pan arc does not enforce that constraint. Plan pitch, yaw and tip position together and measure slip.

## Proposed primitive phases

1. Deploy to a collision-checked hover beside/forward of the arm.
2. Plant slowly and establish contact.
3. Increase support incrementally until BOTH front wheels clear while BOTH rear wheels stay loaded. Start with a small clearance target, not a large lift.
4. Hold the lifted pose without yaw to establish lift feasibility and stability.
5. Execute a small yaw while maintaining the ground support and front clearance.
6. Lower both front wheels under control, unload the tip and retract through a checked path.

Develop left/right independently: pan limits, battery, adapter and camera make the rig asymmetric. Existing 2.5 rad/s forward-stroke cap is not an appropriate initial turning test speed merely because forward strokes completed.

## Offline investigation to implement next

Create a Linux project-contained environment under penny-rua/.tools and/or .venv, without changing system Python or navigation services. Resolve model assets from the saved hardware-state model for offline work, preserving upstream RUA. Do not silently apply saved motor settings to hardware.

Instrument the simulator per frame with front-left/front-right and rear-left/rear-right clearance, normal force and contact flags; pitch/roll/yaw; tip world position and contact slip; rear-axle midpoint and deck-centre displacement; each joint torque/limit margin; tracking error; self/equipment/floor contacts. Existing aggregate wheel-lift and peak-load metrics are insufficient.

First sweep reachable planting points and low-speed lift depths with zero yaw. Reject IK errors, clearance failures, joint limits, torque saturation, rear contact loss, side tipping and unintended floor contact. Use actual actuator torque assumptions rather than interpreting controller effort percentages as newton-metres. Test sensitivity to COM, floor height, friction and truck stiffness.

Only after stable lift-and-lower candidates exist, add small left/right yaw targets (initial offline candidates 5 and 10 degrees), using unconstrained board dynamics. Measure achieved yaw, rear-axle drift, wheel clearance throughout, recovery stability and repeatability. Preserve failed runs as diagnostics, never as replayable hardware traces.

## Physical measurements needed before interpreting simulation

Confirm current mounting positions and cable routing after the prior collision. Measure rear/front axle positions, floor-to-base height, footprint, and battery/Jetson locations and masses. Weigh front and rear axles on a level board if practical: for wheelbase L, combined COM distance from rear contacts is approximately L * W_front / (W_front + W_rear). Arm pose must be recorded because it changes the COM. The stored FLOW model predates the Jetson transfer; include the Jetson and any extra onboard equipment if mounted.

For physical validation, first establish a read-only arm connection and identity/calibration agreement, then obtain current-conversation authorization for supervised motion with cutoff available. Test lift-and-lower before yaw. Use side/overhead observation or external markers to verify front-wheel lift, heading and rear-axle drift; the current navigation service is not calibrated odometry and its forward view cannot observe every arm-ground hazard.
