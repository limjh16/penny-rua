"""An SO-101 bolted to an unpowered penny board, on a floor. All numbers are SI.

Board numbers are from published 22-inch penny specs where they exist; the rest (marked GUESS)
must be measured on the real board. World +X is the way the board points at the start.
"""
import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import sys
if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
import warnings

import mujoco

warnings.filterwarnings("ignore", message="Attach conflict")

ROOT = Path(__file__).resolve().parents[1]
ARM_XML = ROOT.parent / "board-config/so101/board-model/robot-soft-gripper-camera.xml"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TRUCK_LIMIT = 20.0               # degrees: MjSpec reads joint ranges in degrees
REST = [0.0, -1.70, 1.55, 1.2, 0.0]


@dataclass(frozen=True)
class RiverRig:
    # Full box extents in board axes. +X runs from the power station to the arm.
    size: tuple = (.212, .255, .113)
    mass: float = 3.55
    x: float = -.148
    plug_size: tuple = (.045, .052, .074)
    plug_mass: float = .10
    oak_size: tuple = (.0231, .097, .0295)
    oak_x: float = .266
    oak_mass: float = .091
    tape_mass: float = .065


@dataclass(frozen=True)
class Board:
    length: float = 0.56
    width: float = 0.152
    wheelbase: float = 0.289
    deck_top: float = 0.10          # GUESS: floor to deck top
    board_mass: float = 1.9         # complete board
    wheel_radius: float = 0.0295
    wheel_width: float = 0.045
    wheel_mass: float = 0.10
    wheel_y: float = 0.055          # GUESS: wheel centre from the middle line
    truck_angle: float = math.radians(45)   # steering axis from horizontal
    truck_stiffness: float = 20.0   # GUESS: N m/rad about the steering axis (bushings)
    rolling_coefficient: float = 0.015      # GUESS: drag / weight, bearings plus urethane
    wheel_friction: float = 0.8
    tip_friction: float = 0.8       # GUESS: TPU fingers on the floor
    arm_x: float = 0.13             # arm base from the board's middle
    arm_yaw: float = 0.0
    ballast_mass: float = 0.0       # e.g. the battery
    ballast_x: float = -0.15
    torque_limit: float = 2.94      # 12 V STS3215; the 7.4 V servo is about 1.9
    wrist_mass: float = 0.0         # weight strapped to the gripper, to lean the board
    cone_height: float = 0.20
    river: RiverRig | None = None
    obstacles: tuple = field(default=())    # (x, y, radius)


def fit_river(deck, r):
    # Fixed to the deck. Separate bodies keep shoulder/payload contacts enabled.
    dark, tape = [.085, .09, .105, 1], [.52, .53, .54, 1]
    def box(name, pos, size, mass=0., color=dark):
        parent = deck.add_body(name=name, pos=pos) if mass else deck
        parent.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, mass=mass,
                        pos=[0, 0, 0] if mass else pos, size=[v/2 for v in size],
                        rgba=color, contype=int(bool(mass)), conaffinity=int(bool(mass)))
    l, w, h = r.size
    face = r.x + l/2
    box("river3", [r.x, 0, h/2], r.size, r.mass)
    box("adapter", [face + r.plug_size[0]/2, .079, .061], r.plug_size, r.plug_mass)
    box("oak_d_pro_w", [r.oak_x, 0, r.oak_size[2]/2], r.oak_size, r.oak_mass)
    box("panel", [face+.0005, 0, h/2], [.001, w-.012, h-.014], color=[.025,.025,.03,1])
    box("display", [face+.0015, -.015, .076], [.001,.065,.029], color=[.09,.13,.16,1])
    for i, x in enumerate((r.x-.078, r.x-.010, r.x+.046)):
        box(f"band{i}", [x,0,h/2], [.046,w+.002,h+.002], color=tape)
    box("oak_tape", [r.oak_x-.002,0,r.oak_size[2]/2], [.016,r.oak_size[1]+.002,r.oak_size[2]+.002], color=tape)
    front = r.oak_x + r.oak_size[0]/2
    for i, y in enumerate((-.0375, 0, .0375)):
        deck.add_geom(name=f"lens{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                      size=[.006, .0005, 0], pos=[front,y,r.oak_size[2]/2],
                      quat=[2**-.5,0,2**-.5,0], rgba=[.21,.25,.29,1],
                      contype=0, conaffinity=0, mass=0)
    # MuJoCo looks along local -Z, image up is local +Y. Raw image is inverted.
    deck.add_camera(name="oak_rgb", pos=[front+.001,0,r.oak_size[2]/2],
                    xyaxes=[0,1,0, 0,0,-1], fovy=72)
    for i, y in enumerate((-.054,.054)):
        box(f"mount_tape{i}", [.132,y,.0005], [.159,.035,.001], color=tape)


def build(b: Board = Board(), timestep: float = 0.002) -> mujoco.MjModel:
    G, J = mujoco.mjtGeom, mujoco.mjtJoint
    s = mujoco.MjSpec()
    arm = mujoco.MjSpec.from_file(str(ARM_XML))
    o = s.option
    o.timestep, o.cone, o.impratio = timestep, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    arm.option.timestep, arm.option.iterations, arm.option.ls_iterations = timestep, o.iterations, o.ls_iterations
    o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720
    s.visual.headlight.ambient = [0.35] * 3
    s.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[.82, .83, .85], rgb2=[.72, .74, .77], width=200, height=200)
    mat = s.add_material(name="grid", texrepeat=[5, 5], texuniform=True)   # 0.2 m squares
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    w = s.worldbody
    w.add_light(pos=[0, 0, 4], dir=[0.2, 0.2, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    w.add_geom(name="floor", type=G.mjGEOM_PLANE, size=[0, 0, .05], material="grid", friction=[b.wheel_friction, .005, .0001])
    deck = w.add_body(name="board", pos=[0, 0, b.deck_top])
    deck.add_freejoint(name="board")
    deck_mass = b.board_mass - 4 * b.wheel_mass - 2 * 0.25
    if b.river:
        vertices = []
        for sign in (-1, 1):
            for i in range(-8, 9):
                angle = i*math.pi/16
                for z in (-.012, 0):
                    vertices.extend([sign*(b.length/2-.056+.056*math.cos(angle)),
                                     b.width/2*math.sin(angle), z])
        s.add_mesh(name="cruiser", uservert=vertices)
        deck.add_geom(name="deck", type=G.mjGEOM_MESH, meshname="cruiser",
                      mass=deck_mass+b.river.tape_mass, rgba=[.025,.50,.75,1])
    else:
        deck.add_geom(name="deck", type=G.mjGEOM_BOX, size=[b.length/2,b.width/2,.006],
                      pos=[0,0,-.006], mass=deck_mass, rgba=[.1,.65,.7,1])
    if b.ballast_mass:
        deck.add_geom(name="ballast", type=G.mjGEOM_BOX, size=[.06, .05, .025], pos=[b.ballast_x, 0, .026],
                      mass=b.ballast_mass, rgba=[.25, .25, .3, 1])
    payload = 0.
    if b.river:
        r = b.river
        fit_river(deck, r)
        payload = r.mass + r.plug_mass + r.oak_mass + r.tape_mass
    drag = b.rolling_coefficient * (b.board_mass + payload + .712680429 + b.ballast_mass + b.wrist_mass) * 9.81 * b.wheel_radius / 4
    for end, sign in (("front", 1), ("rear", -1)):
        # The hanger turns about an axis in the board's middle plane. Leaning the deck to a side
        # turns the front axle into the lean and the rear axle out of it, as on a real board.
        axle_z = b.wheel_radius - b.deck_top
        t = deck.add_body(name=f"truck_{end}", pos=[sign * b.wheelbase / 2, 0, axle_z])
        t.add_joint(name=f"truck_{end}", type=J.mjJNT_HINGE, pos=[0, 0, 0.02],
                    axis=[math.cos(b.truck_angle), 0, sign * math.sin(b.truck_angle)],
                    stiffness=b.truck_stiffness, damping=0.3, armature=1e-3, limited=True,
                    range=[-TRUCK_LIMIT, TRUCK_LIMIT])
        t.add_geom(type=G.mjGEOM_CAPSULE, fromto=[0, -.03, 0, 0, .03, 0], size=[.009, 0, 0], mass=.25,
                   rgba=[.6, .6, .62, 1], contype=0, conaffinity=0)
        for side, y in (("l", b.wheel_y), ("r", -b.wheel_y)):
            wh = t.add_body(name=f"wheel_{end}_{side}", pos=[0, y, 0])
            wh.add_joint(name=f"wheel_{end}_{side}", type=J.mjJNT_HINGE, axis=[0, 1, 0], frictionloss=drag, damping=1e-5)
            wh.add_geom(name=f"wheel_{end}_{side}", type=G.mjGEOM_CYLINDER, size=[b.wheel_radius, b.wheel_width / 2, 0],
                        quat=[math.sqrt(.5), math.sqrt(.5), 0, 0], mass=b.wheel_mass, rgba=[.92, .61, .18, 1],
                        friction=[b.wheel_friction, .005, .0001], contype=1, conaffinity=1)
            if b.river:
                wh.add_geom(type=G.mjGEOM_CYLINDER, size=[.009,b.wheel_width/2+.001,0],
                            quat=[math.sqrt(.5),math.sqrt(.5),0,0], mass=0,
                            rgba=[.27,.25,.21,1], contype=0, conaffinity=0)
    for name in JOINTS + ["gripper"]:
        arm.actuator(name).forcerange = [-b.torque_limit, b.torque_limit]
    for body in arm.bodies:
        for g in body.geoms:
            if b.river and g.type == G.mjGEOM_MESH and g.rgba[0] > .9:
                g.rgba = [.92,.91,.87,1]
            if g.type == G.mjGEOM_MESH and g.meshname in ("fixed_finger", "moving_finger"):
                g.priority, g.friction = 1, [b.tip_friction, .005, .0001]
                g.rgba = [.94,.93,.89,1] if b.river else [.2,.2,.2,1]
    if b.wrist_mass:
        # its own body: the arm's links carry explicit inertias, which ignore added geoms
        arm.body("gripper_link").add_body(name="wrist_weight", pos=[0, 0, -.02]).add_geom(
            type=G.mjGEOM_CYLINDER, size=[.022, .02, 0], mass=b.wrist_mass, rgba=[.15, .15, .2, 1], contype=0, conaffinity=0)
    f = deck.add_frame(pos=[b.arm_x, 0, 0], quat=[math.cos(b.arm_yaw / 2), 0, 0, math.sin(b.arm_yaw / 2)])
    f.attach_body(arm.worldbody.first_body(), "arm_", "")
    for i, (x, y, r) in enumerate(b.obstacles):
        w.add_geom(name=f"cone{i}", type=G.mjGEOM_CYLINDER, size=[r, b.cone_height / 2, 0], pos=[x, y, b.cone_height / 2], rgba=[1, .5, 0, 1])
    s.add_exclude(bodyname1="board", bodyname2="arm_shoulder_link")
    return s.compile()
