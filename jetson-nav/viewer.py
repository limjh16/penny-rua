#!/usr/bin/env python3
import json
import os
import time
from pathlib import Path
import depthai as dai
import numpy as np
import cv2
from preview_cloud import make_preview

out = Path.home() / 'oak-viewer'
live = Path('/dev/shm/oak-nav-bb')
live.mkdir(mode=0o700, exist_ok=True)


def atomic_image(path, frame):
    ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
        temp = path.with_suffix('.tmp')
        temp.write_bytes(encoded.tobytes())
        os.replace(temp, path)


def atomic_cloud(points, colors, timestamp, sequence, width, height):
    target = live / 'cloud.npz'
    with (live / 'cloud.tmp').open('wb') as stream:
        np.savez(stream, xyz=np.asarray(points, dtype=np.float32),
                 rgb=np.asarray(colors, dtype=np.uint8), width=width, height=height,
                 timestamp=timestamp, sequence=sequence)
    os.replace(live / 'cloud.tmp', target)


mount = json.loads((out / 'mount-transform.json').read_text())
with dai.Pipeline() as pipeline:
    remote = dai.RemoteConnection(address='0.0.0.0', webSocketPort=8765, httpPort=8082)
    device = pipeline.getDefaultDevice()
    print('Device:', device.getDeviceName(), device.getDeviceId(), 'USB:', device.getUsbSpeed(), flush=True)
    print('IR drivers:', device.getIrDrivers(), flush=True)
    print('IR requested: dot projector 50%, floodlight 50%; applied after pipeline start', flush=True)
    print('Mount transform:', mount, flush=True)
    color = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    color_out = color.requestOutput((640, 400), type=dai.ImgFrame.Type.RGB888i, resizeMode=dai.ImgResizeMode.CROP, fps=10, enableUndistortion=True)
    depth = pipeline.create(dai.node.Depth).build(dai.node.Depth.Algorithm.STEREO, fps=10, size=(640, 400))
    depth.setConfig(dai.node.StereoDepth.PresetMode.ROBOTICS)
    depth.setAlignTo(color_out)
    pc = pipeline.create(dai.node.PointCloud)
    pc.initialConfig.setLengthUnit(dai.LengthUnit.METER)
    pc.initialConfig.setOrganized(True)
    pc.initialConfig.setTransformationMatrix(mount['camera_to_upright'])
    print('Applied point cloud transform:', pc.initialConfig.getTransformationMatrix(), flush=True)
    depth.depth.link(pc.inputDepth)
    print('Stereo preset:', depth.getResolvedConfig(), flush=True)
    for node in depth.getAllNodes():
        if isinstance(node, dai.node.StereoDepth):
            node.initialConfig.setLeftRightCheckThreshold(3)
            print('Stereo consistency threshold: 3; confidence:', node.initialConfig.getConfidenceThreshold(), flush=True)
    color_out.link(pc.inputColor)
    upright = {}
    for name, source in [('rgb', color_out), ('depth', depth.depth)]:
        manip = pipeline.create(dai.node.ImageManip)
        manip.setRunOnHost(True)
        manip.initialConfig.addRotateDeg(mount['image_rotation_degrees'])
        manip.setMaxOutputFrameSize(640 * 400 * 3)
        source.link(manip.inputImage)
        upright[name] = manip.out
    preview_queues = {
        'rgb': remote.addTopic('RGB', group='OAK-D', maxSize=1, blocking=False),
        'depth': remote.addTopic('Depth', group='OAK-D', maxSize=1, blocking=False),
        'pointcloud': remote.addTopic('Point cloud', group='OAK-D', maxSize=1, blocking=False),
    }
    queues = {
        'rgb': upright['rgb'].createOutputQueue(maxSize=1, blocking=False),
        'depth': upright['depth'].createOutputQueue(maxSize=1, blocking=False),
        'pointcloud': pc.outputPointCloud.createOutputQueue(maxSize=1, blocking=False),
    }
    counts = dict.fromkeys(queues, 0)
    published = dict.fromkeys(queues, 0.)
    timings = {}
    last_preview = last_telemetry = 0.
    last = 0
    pipeline.start()
    ir_dot_ok = device.setIrLaserDotProjectorIntensity(0.5)
    ir_flood_ok = device.setIrFloodLightIntensity(0.5)
    ir_status = {'dot_projector_intensity': 0.5, 'dot_projector_command_ok': ir_dot_ok, 'floodlight_intensity': 0.5, 'floodlight_command_ok': ir_flood_ok}
    (out / 'ir-status.json').write_text(json.dumps(ir_status, indent=2) + '\n')
    print('IR applied:', ir_status, flush=True)
    remote.registerPipeline(pipeline)
    print('VIEWER READY port 8082 on all Jetson interfaces', flush=True)
    while pipeline.isRunning():
        for name, queue in queues.items():
            msg = queue.tryGet()
            if msg is None:
                continue
            counts[name] += 1
            now = time.monotonic()
            age = max(0., (dai.Clock.now() - msg.getTimestamp()).total_seconds())
            timings[name] = {'source_age_ms': round(age*1000, 1),
                             'captured_at': time.time()-age, 'received_at': time.time(),
                             'sequence': counts[name]}
            points = colors = None
            if name in ('rgb', 'depth'):
                preview_queues[name].send(msg)
            elif now-last_preview >= .2:
                last_preview = now
                points, colors = msg.getPointsRGB()
                preview_queues[name].send(make_preview(points, colors, msg))
            if now - published[name] >= 0.075:
                published[name] = now
                if name == 'rgb':
                    atomic_image(live / 'rgb.jpg', msg.getCvFrame())
                elif name == 'depth':
                    frame = msg.getFrame()
                    image = cv2.applyColorMap(cv2.convertScaleAbs(frame, alpha=255/5000), cv2.COLORMAP_TURBO)
                    image[frame == 0] = 0
                    atomic_image(live / 'depth.jpg', image)
                else:
                    if points is None:
                        points, colors = msg.getPointsRGB()
                    atomic_cloud(points, colors, timings[name]['captured_at'], counts[name], msg.getWidth(), msg.getHeight())
            if counts[name] % 100 == 10:
                if name == 'rgb':
                    cv2.imwrite(str(out / 'rgb.jpg'), msg.getCvFrame())
                elif name == 'depth':
                    frame = msg.getFrame()
                    np.save(out / 'depth.npy', frame)
                    image = cv2.applyColorMap(cv2.convertScaleAbs(frame, alpha=255/5000), cv2.COLORMAP_TURBO)
                    image[frame == 0] = 0
                    cv2.imwrite(str(out / 'depth.jpg'), image)
                    print('Depth frame:', frame.shape, 'valid pixels:', int(np.count_nonzero(frame)), flush=True)
                else:
                    if points is None:
                        points, colors = msg.getPointsRGB()
                    points = np.asarray(points)
                    colors = np.asarray(colors)
                    valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
                    points, colors = points[valid], colors[valid]
                    np.savez_compressed(out / 'pointcloud.npz', xyz=points, rgb=colors)
                    print('Point cloud:', points.shape, 'colors:', colors.shape, 'Z meters:', float(points[:,2].min()) if len(points) else None, float(points[:,2].max()) if len(points) else None, flush=True)
        if time.monotonic()-last_telemetry >= .5:
            last_telemetry = time.monotonic()
            meta = {'timestamp': time.time(), 'streams': timings, 'preview_max_points': 20000,
                    'preview_cloud_max_fps': 5, 'source_target_fps': 10}
            temp = live/'timing.tmp'
            temp.write_text(json.dumps(meta))
            os.replace(temp, live/'timing.json')
        if time.monotonic() - last > 10:
            last = time.monotonic()
            status = {'time': time.time(), 'frames': counts}
            (out / 'status.json').write_text(json.dumps(status))
            print(status, flush=True)
        if remote.waitKey(1) == ord('q'):
            break
        time.sleep(0.005)
