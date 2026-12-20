"""Offline acceptance tests and optional rendering of the checked trace."""

import json
import sys

import mujoco
import numpy as np

from pennysim.board import ROOT
from pennysim.clearance import Sweep, UnsafeStroke
from pennysim.trials import preview


def render(m, trace, samples):
    from PIL import Image

    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    m.light_diffuse[:] *= 0.58
    m.vis.headlight.diffuse[:] = 0.27
    m.vis.headlight.specular[:] = 0
    m.vis.quality.shadowsize = 2048
    output = Image.new("RGB", (1280, 720))
    with mujoco.Renderer(m, 360, 640) as renderer:
        push = next(i + 1 for i, x in enumerate(samples) if x["phase"] == "push")
        for i, (frame, az, el) in enumerate(
            [(0, 103, -18), (0, 8, -76), (push + 17, 121, -18), (0, 0, 0)]
        ):
            d.qpos[:] = trace[frame]
            mujoco.mj_forward(m, d)
            cam.distance = [0.77, 0.97, 1.02, 0.8][i]
            cam.lookat[:] = [d.qpos[0], d.qpos[1] - (0.13 if i == 2 else 0), 0.12]
            cam.azimuth, cam.elevation = az, el
            renderer.update_scene(d, camera=cam if i != 3 else "oak_rgb")
            output.paste(
                Image.fromarray(renderer.render()), (640 * (i % 2), 360 * (i // 2))
            )
    output.save(ROOT / "results/river3.png")


def main():
    reports = {}
    for seq in [
        [(1, 0.0)],
        [(-1, 0.0)],
        [(1, 1.0), (-1, -1.0), (1, 0.0), (1, -0.5), (-1, 0.5)],
    ]:
        report, m, trace = preview(seq)
        samples = report.pop("samples")
        print(
            seq,
            report["forward_cm"],
            report["clearance_mm"],
            report["wheel_lift_mm"],
            flush=True,
        )
        assert report["forward_cm"] > 0
        reports[str(seq)] = report
    sweep = Sweep(m)
    assert any(
        m.body(m.geom_bodyid[g]).name == "arm_wrist_camera_board_link"
        for g in sweep.parts
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    axes = d.camera("oak_rgb").xmat.reshape(3, 3)
    assert np.allclose(-axes[:, 2], [1, 0, 0]) and np.allclose(axes[:, 1], [0, 0, -1])
    for name, q in [
        ("oak_d_pro_w", [0.1975, -1.4082, 1.6089, 0.4834, 2.5753, 0.3481]),
        ("river3", [0.4866, -1.5097, -1.5453, -0.601, 0.1976, 0.1829]),
    ]:
        guard = Sweep(m)
        assert (
            guard.distances(np.array(q))[list(guard.obstacles).index(m.geom(name).id)]
            < 0
        )
        try:
            guard.check(q)
        except UnsafeStroke as exc:
            assert name in str(exc)
        else:
            raise AssertionError(name)
    # Clear endpoints with the camera between them.
    guard = Sweep(m)
    guard.check([-0.95, -1.4082, 1.6089, 0.4834, 2.5753, 0.3481])
    end = np.array([0.95, -1.4082, 1.6089, 0.4834, 2.5753, 0.3481])
    assert (guard.distances(end) > guard.buffer).all()
    try:
        guard.check(end)
    except UnsafeStroke as exc:
        assert "oak_d_pro_w" in str(exc)
    else:
        raise AssertionError("swept collision missed")
    (ROOT / "results/river3_checks.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )
    if "--render" in sys.argv:
        render(m, trace, samples)


if __name__ == "__main__":
    main()
