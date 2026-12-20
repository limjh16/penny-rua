# Backward motion

`stream_back.stream_backward()` reverses the periodic forward cycle in time.
Both directions use one continuous streaming clock with rounded phase joins.
The underlying path is:

`near-up → reversed blended recovery → reverse grounded sweep → vertical lift → near-up`

It reuses the forward calibration, kinematics, speed limits and sampled recovery
path. Every stroke ends at near-up, including a one-stroke run. Actual board
displacement is not inferred from commanded arm motion.

On the Jetson, a standalone run homes first:

```sh
/home/bb/penny-motion/backward --live --enable --count 1
/home/bb/penny-motion/backward --live --enable --until-front-clear
```

The second command repeats reverse strokes until the existing local front
corridor checker reports clear continuously for 0.3 seconds. It then cancels
the native RUA job and holds. The short dwell avoids one-frame clear flicker.
It uses the small local checker response.
Ctrl-C cancels the job as well. Importing the module or omitting `--live`
sends no motion commands.

Inside an existing agent session, call `stream_backward(count=1,
resume_start=observed_joints)` or supply `guard_job(job, produce)` for cancellation.
The standalone launcher homes on every launch; the primitive API leaves entry
policy to its caller. Do not apply the forward front-blocked cancellation
condition to a retreat, since a front obstacle is why the retreat is requested.

This primitive has not been executed on hardware. It is separate from the
forward runner and does not automatically activate obstacle retreat there.
