# Lift-and-turn research checkpoint

All turn results in this document are simulations on the Jetson. Hardware was handed back for other work; do not send further hardware commands until the user makes it available again.

## What is demonstrated

The offline experiment uses MuJoCo free-board dynamics with rigid fingers, independently rotating wheels, the saved RIVER 3/OAK rig, and the existing nominal actuator model. Board pose is not prescribed after initialization. No external force lifts or turns the deck. The arm starts already hovering; deployment from an arbitrary hardware pose has not been established.

`experiments/lift_yaw_sim.py` plants the fingers, increases a downward target until both front wheels are clear and both rear wheels remain loaded, commands a continuous relative-tip arc, lowers onto all four wheels and releases the fingers. Measurements come from MuJoCo ground truth. The press preload must survive the transition to yaw; replacing the command with the achieved tip position releases the lift.

For the nominal 2 N m/rad truck model, complete 3-degree command cycles retained approximately +3.03 and -2.95 degrees of net board rotation after landing. A 5-degree command also completed in both directions, retaining about +5.31 and -5.09 degrees. An 8-degree command exceeded the roll or front-clearance bounds in these profiles.

For a stiffer 20 N m/rad truck model, complete 3-degree cycles retained about +2.88 and -2.93 degrees. A right 5-degree command retained -4.95 degrees. The left 5-degree and right 8-degree pivots rotated the board, but their recovery paths failed the OAK clearance check. That is a limitation of this recovery path, not evidence of an intrinsic board yaw stop.

These are tested per-cycle ranges, not maximum physical board angles. Larger net turns may use repeated plant/pivot/lower cycles, but repeatability and replanting have not been tested. There is no measured absolute physical yaw limit.

## Candidate geometry

Nominal deck: 575 x 145 mm; wheelbase 335 mm; loaded mass 6.419 kg. Contact X is +305 mm from deck centre (about 17.5 mm beyond the nominal nose), with a 20 mm lateral bias toward the intended turn. Fingers lean inward by 0.45 rad, approximately 26 degrees. Bias and initial clearance differ between directions because the rig is asymmetric.

A ground-supported yaw works by maintaining the ground contact while moving the tip relative to the deck, so the deck turns over the rear wheels. The rear wheels can roll in opposite directions. The downward support replaces weight-shift steering.

Moving contact 10 mm farther forward reduced required fingertip force slightly but raised shoulder torque and did not improve lift at the same target depth. The lower-torque closer contact is the current candidate.

## Actuator limits and uncertainty

Source: https://docs.waveshare.com/ST3215_Servo

The listed 12 V version has rated/stall torque budgets of about 0.98/2.94 N m; the 7.4 V version about 0.49/1.91 N m. The SO-101 parts guide explicitly allows either follower variant: https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts

`pennysim/servo_limits.py` separates these budgets. `for_simulation(..., budget="rated")` selects the rated force ceiling; `budget="stall"` selects the stall ceiling. This does not identify the installed servo variant or set a permitted stall duration. No physical controller limits or motor registers were changed.

The successful lift/turn cases use the 12 V stall ceiling and require roughly 1.7-1.8 N m at the shoulder. The rated-torque simulation failed to lift. Servo stiffness is not calibrated: the model shoulder gain is 65.4 N m/rad, and lower-gain sensitivity tests can fail clearance or tracking. Vendor stall torque is not a continuous holding rating. Supply voltage, servo variant, loaded response and allowable duty cycle still need physical confirmation.

The model has no finger deformation. The physical trial's missing travel was accompanied by recorded shoulder tracking error. A 60 mm press request stopped when shoulder error exceeded 0.100 rad; the user observed no wheel lift. Increasing depth alone is not a validated solution.

## Ground-truth criteria

Both front wheels must retain clearance; both rear wheels must carry load; the fingers must provide support. The experiment stops on its 8-degree roll bound, 1 mm front-clearance bound during yaw, equipment clearance failures, unreachable geometry, and simulated tracking/load protections. A completed cycle additionally requires all four wheels loaded and the finger unloaded. Net board yaw is measured from before planting through final release, distinct from pivot-only yaw while lifted.

## Artifacts and commands

- `results/simulated-yaw.gif`: initial successful pivot animation with ground-truth top view; it ends while lifted, before the later full-cycle extension.
- `results/simulated-lift.png`: successful initial lift frame.
- `results/yaw-envelope/`: per-angle full-cycle reports and physics traces.
- `results/physical-*.json`: prior physical observations and stop records.
- `experiments/press_feasibility.py`: quasi-static torque and lift-onset screen.
- `experiments/yaw_envelope.py`: adaptive per-direction full-cycle sweep.

Offline example from `/home/bb/penny-rua`:

```sh
./dev .venv-turn/bin/python -m experiments.lift_yaw_sim --x .305 --y .020 --lean -.45 --budget stall --lift-mm 12 --yaw 3 --truck-stiffness 2
```

Saved free-body qpos arrays are simulation states, not hardware joint-command traces. Before a real turn, establish the revised contact and verify an actual two-front-wheel lift with the user. Keep the existing controller protections and stop rather than increasing pressure through another tracking trip.
