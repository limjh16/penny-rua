# Current physical-arm implementation

The tested hardware entry point is `stream_push.py`. See [WORKING_STATE.md](WORKING_STATE.md) for the tuned parameters, calibration changes, known limitations and exact commands.

The earlier agent tools below use older motion primitives and simulator observations. The tuned streaming primitive is not yet registered as a RUA agent tool.

This repository currently depends on sibling `rua/` and parent-level `board-config/`, `so101-setup/` and `dev` from the Hebbian project. Saved copies of these external deployment assets are now included in [hardware-state](hardware-state/README.md). The current launch paths still use the parent-level layout; see that document for restoration requirements.

---

# Penny RUA trial lab

Start from the hebbian project root with `./dev ./penny-rua/lab` and open
[Trial lab](http://127.0.0.1:8814/). The lab uses the Mac checkout's existing
RUA Python environment. All simulation is local and offline.

**Physical clearance remains unverified.** The arm previously hit the front
camera. Its pose at impact and subsequent mount changes are unknown. The
later disabled joint reading does not identify the contact pose. Do not use
these traces as motor commands. The older streaming launcher refuses this rig
because its second IK solve and automatic retry paths have no swept preflight.

## Comparing a trial

- Select side and glide lean. Open **Measured setup** to override estimates
  for simulation. Place the origin halfway along the deck, X positive toward
  the OAK. Arm X is the base frame, 38.8 mm behind the pan axis when aligned.
  The preview image always shows the nominal geometry.
- **Run simulation** saves one checked stroke from rest, including deployment
  and recovery to tuck. Failed paths never produce a replay record.
- **Start recording** times an independently conducted observation. Mark
  events and describe each in order in notes. Stop, enter measured travel of
  the deck centre and save. Unknown lateral travel and yaw may stay blank.
  Recording neither starts nor stops the robot. The optional arm 3 checkbox
  reads local RUA state only during recording, roughly every 180 ms plus CLI
  latency. It checks the robot ID and counts failed reads. It does not capture
  OAK video, wheel odometry or power data. Unsaved data stays in the page.
- The comparison uses the latest saved pair for that side and lean. Check
  geometry and surface in JSON before interpreting differences. Export CSV
  for summaries or JSON for individual samples under `recordings/trials/`.
  Physical displacement is manual. Arm tool coordinates are base-relative.
  Simulated pose samples use metres and radians, joint values use degrees.

## Photo rig and assumptions

- [Decathlon Yamba 100](https://www.decathlon.co.uk/p/cruiser-skateboard-yamba-100-yellow-green/15282/c233c45c228m8584707)
  is a provisional match. Its listed 575 × 145 mm deck and 59 mm wheels
  set scale. Verify the SKU, estimated 335 mm wheelbase, 92 mm deck height,
  1.9 kg bare board, flat rounded deck, truck stiffness 2 N m/rad, friction,
  bearing drag and wheel spacing. Wheelbase is inferred from the two side views.
- [EcoFlow RIVER 3](https://ge.ecoflow.com/en/product/ecoflow-river-3-portable-power-station/)
  alone is 3.55 kg, 255 mm across, 212 along and 113 high. The centre is
  estimated at X −148 mm, with ports toward the arm. A separate 45 × 52 × 74 mm
  adapter at Y +79 mm weighs an estimated 100 g. Tape and wiring contribute
  an estimated 65 g spread over the deck. Flexible wires and tether drag,
  tape slip, battery internal mass distribution and deck flex are unmodeled.
- [Luxonis OAK-D Pro W](https://checkout.luxonis.com/products/oak-d-pro-w)
  is 91 g, 97 mm across, 23.1 deep and 29.5 high, X +266 mm. The fixed
  `oak_rgb` view looks forward with 180° roll and assumes the
  [IMX378's 72° vertical field](https://docs.luxonis.com/hardware/products/oak-d-pro-w).
  This is a pinhole approximation. The SO-101 wrist camera is a separate moving
  assembly. The arm base is at +85 mm, centred laterally with zero yaw.
  Total modeled mass is 6.419 kg. The folded starting pose is an approximation
  adjusted to avoid self-contact, independent of live readings.
- `pennysim/clearance.py` checks the moving arm meshes, both jaws and wrist
  camera against the OAK, RIVER and adapter. It bounds motion between 50 Hz
  commanded poses and separately between 2 ms simulated states with joint
  travel times link reach. It subdivides ambiguous segments and rejects
  unresolved paths. Buffers of 20, 25 and 25 mm respectively are engineering
  estimates for tape, lenses and placement error. They do not cover arbitrary
  mount changes. The rig uses the existing simulator tracking margin of 0.2 rad.
- `results/river3_table_0.035.json` is for rolling transitions at 0.035 m/s,
  with 3 initial leans and 10 kick/lean choices. The 90-case
  [sweep](results/river3_sweep.txt) includes three friction/steering settings.
  Some opposite-side transitions barely advance. Full course performance
  and live operation are unverified. [From-rest tests](results/river3_checks.json)
  separately exercise entry, push, crossing, recovery and deliberate collisions.

![Side view, overhead, push and raw inverted OAK view](results/river3.png)

From the project root run the following checks through the environment wrapper.

```sh
./dev bash -c 'py="$PWD/rua/.venv/bin/python"; cd penny-rua && "$py" -m experiments.lab_check'
./dev bash -c 'py="$PWD/rua/.venv/bin/python"; cd penny-rua && "$py" -m experiments.river_check'
./dev bash -c 'py="$PWD/rua/.venv/bin/python"; cd penny-rua && "$py" -m experiments.flow_table'
```

Append `--render` to the river_check module command for the image.

---

## Historical prototype notes

The original bare-board demonstrations below use different mounts, old
Linux environments and server ports that can overlap the real arm.
Do not use these launch instructions for the photo rig.

### Penny board + SO-101 on RUA (simulation prototype)

Two ways to move. **Skating** (arm in the middle, kicks, glides, turns by leaning) is the newer one; **paddling** is below.

## Skating

    ./serve_skate.sh park &                                    # RUA server + physics + tools (courses: flow, park, park_wide)
    .venv-rua/bin/python skate_agent.py call look
    .venv-rua/bin/python skate_agent.py call skate_to '{}'     # one call skates the whole course
    touch /tmp/penny-srv/stop

- `skate_agent.py` the two LLM tools; `pennysim/flow.py` stroke, route choice, planner, on-the-way learning
- `skate_rua.py` streams the motion to RUA as one live job at 50 Hz
- The trucks must be loose: results are good up to stiffness 2.1 N m/rad in `FLOW`, poor above about 2.3
- `results/flow_table_0.08.json` is how far and which way each stroke goes. Re-measure it on the real board.
- The simulator-only profile raises RUA's `static_margin_radians` from 0.1 to 0.2 so the push does not trip it

## Paddling

The arm stands on the tail, facing backwards, and pushes the floor with its closed fingertips.

| Tool | What it does | Measured through the RUA server |
|---|---|---|
| `kick()` | strong push, then coast | about 17 cm, 5 s |
| `nudge(cm)` | precise push, held to a stop | 3-13 cm, 5 s |
| `turn(deg)` | sideways sweep behind the tail | up to 30 deg, 9 s |
| `look()` | goal and cones relative to the nose | simulator pose; needs an overhead camera + marker for real |

    ./run_course.sh slalom                 # server + physics + scripted planner (also: gauntlet)
    ./run_server.sh gauntlet               # or drive it as an agent: start this,
    .venv-rua/bin/python penny_agent.py serve gauntlet    # then this,
    ./t.sh look ; ./t.sh turn '{"degrees": -20}' ; ./t.sh kick
    touch /tmp/penny-srv/stop              # finish and save the trace

- `penny_tools.py` strokes as RUA jobs; `penny_agent.py` tool schemas (`TOOLS`) and the tool server
- `pennysim/` board model, stand-alone rig, planner, RUA simulator bridge (`plant.py`)
- `rua/robots/so101/profiles/penny.toml` lowers RUA's surface guard to the floor, 10 cm below the arm base
- `experiments/` calibration, 60-course batch, stress tests, video rendering; results in `results/`
- `.venv` (3.12) runs the stand-alone sim; `.venv-rua` (3.14) has the RUA SDK built from `~/rua`
- Board dimensions and stiffness marked GUESS in `pennysim/board.py` must be measured.
