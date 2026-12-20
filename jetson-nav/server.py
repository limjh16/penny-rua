#!/usr/bin/env python3
import argparse
import json
import logging
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import cv2

from planner import Config, Mapper, configure, classify_height, floor_basis
from execution_guard import ExecutionGuard, GuardConflict
from forward_run import ForwardRunner, RunRefused
from astra_launcher import AstraLauncher

ROOT = Path(__file__).resolve().parent
CAMERA = Path.home() / "oak-viewer"
LIVE = Path("/dev/shm/oak-nav-bb")
SETTINGS = ROOT / "settings.json"
lock = threading.RLock()
try:
    config = configure(Config(), json.loads(SETTINGS.read_text())) if SETTINGS.exists() else Config()
except (ValueError, OSError):
    logging.exception("Invalid saved configuration; using defaults")
    config = Config()
mapper = Mapper(config)
execution = ExecutionGuard()
runner = ForwardRunner()
astra = AstraLauncher()
sensor = {"error": None, "source": str(LIVE / "cloud.npz")}


def camera_worker():
    last_seq = None
    while True:
        try:
            with np.load(LIVE / "cloud.npz", allow_pickle=False) as data:
                seq = (float(data["timestamp"].item()), int(data["sequence"].item()))
                if seq == last_seq:
                    time.sleep(0.01)
                    continue
                points = data["xyz"].copy()
                colors = data["rgb"].copy() if "rgb" in data else None
                width = int(data["width"]) if "width" in data else 0
                height = int(data["height"]) if "height" in data else 0
            if time.time()-seq[0] > 1.5 or seq[0]-time.time() > 0.5:
                raise ValueError("Camera snapshot is stale")
            with lock:
                mapper.update(points, captured_at=seq[0])
                execution.evaluate(mapper)
                sensor["error"] = None
                plane, config, grid = mapper.plane, mapper.config, mapper.grid.copy()
            if colors is not None and width*height == len(points):
                valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0.15)
                bgr = colors[:, :3][:, ::-1].copy()
                overlay = np.full_like(bgr, 70)
                if plane is not None:
                    n, d, _ = plane
                    right, forward = floor_basis(n)
                    point_height = points@n+d
                    ground, obstacle = classify_height(point_height, points@forward, config)
                    ix = np.floor((points@right+config.width_m/2)/config.resolution).astype(int)
                    iz = np.floor((points@forward)/config.resolution).astype(int)
                    inside = valid & (ix >= 0) & (ix < grid.shape[1]) & (iz >= 0) & (iz < grid.shape[0])
                    confirmed = np.zeros(len(points), bool)
                    confirmed[inside] = grid[iz[inside], ix[inside]] == 2
                    overlay[ground & valid] = [60, 215, 90]
                    overlay[obstacle & confirmed] = [60, 60, 255]
                    overlay[(point_height < -0.05) & ~ground & valid] = [220, 130, 40]
                overlay[~valid] = 0
                image = cv2.addWeighted(bgr, .5, overlay, .5, 0).reshape(height, width, 3)
                image = cv2.rotate(image, cv2.ROTATE_180)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    tmp = LIVE / "ground.tmp"
                    tmp.write_bytes(encoded.tobytes())
                    os.replace(tmp, LIVE / "ground.jpg")
            last_seq = seq
        except (OSError, ValueError, KeyError, EOFError) as exc:
            with lock:
                sensor["error"] = str(exc)
        except Exception:
            logging.exception("Mapping frame failed")
            with lock:
                sensor["error"] = "Mapping frame failed; see service log"
        time.sleep(0.005)


def state():
    with lock:
        result = mapper.snapshot()
        result["execution"] = execution.snapshot(mapper)
        result["sensor"] = dict(sensor)
    result["run"] = runner.snapshot()
    result["astra_run"] = astra.snapshot()
    try:
        result["ir"] = json.loads((CAMERA / "ir-status.json").read_text())
    except (OSError, ValueError):
        result["ir"] = None
    try:
        result["camera_timing"] = json.loads((LIVE / "timing.json").read_text())
    except (OSError, ValueError):
        result["camera_timing"] = None
    return result


def guard_worker():
    while True:
        with lock:
            execution.evaluate(mapper)
        time.sleep(.05)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if args and not str(args[0]).startswith(("GET /api/", "GET /camera/")):
            logging.info(fmt, *args)

    def respond(self, data, content_type="application/json", status=200):
        if content_type == "application/json":
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/api/state", "/api/plan", "/api/grid", "/api/exploration", "/api/execution"):
            runner.touch(self.client_address[0])
            result = state()
            if path == "/api/plan":
                result = {**result["plan"], "goal": result["goal"], "start": result["start"],
                          "config_version": result["config_version"], "exploration": result["exploration"],
                          "execution": result["execution"]}
            elif path == "/api/execution":
                result = {"sequence": result["sequence"], **result["execution"]}
            elif path == "/api/exploration":
                result = {**result["exploration"], "sequence": result["sequence"],
                          "timestamp": result["timestamp"], "frame": result["frame"]}
            elif path == "/api/grid":
                result = {**result["grid"], "sequence": result["sequence"], "timestamp": result["timestamp"],
                          "frame": result["frame"], "stale": result["stale"]}
            self.respond(result)
        elif path in ("/", "/index.html"):
            self.respond((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path in ("/camera/rgb.jpg", "/camera/depth.jpg", "/camera/ground.jpg"):
            try:
                self.respond((LIVE / path.rsplit("/", 1)[1]).read_bytes(), "image/jpeg")
            except OSError:
                self.respond({"error": "Waiting for camera"}, status=503)
        elif path == "/health":
            result = state()
            ready = not result["stale"] and result["stats"].get("floor") is not None
            self.respond({"ready": ready, "sequence": result["sequence"], "age_s": result["age_s"],
                          "error": result["sensor"]["error"]}, status=200 if ready else 503)
        else:
            self.respond({"error": "Not found"}, status=404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            self.respond({"error": "Cross-origin request refused"}, status=403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 0 or size > 8192:
                raise ValueError("Request too large")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("Content-Type must be application/json")
            body = json.loads(self.rfile.read(size) or b"{}")
            path = urlsplit(self.path).path
            if path == "/api/astra/start":
                runner.authorize(self.client_address[0])
                if runner.snapshot()["state"] == "running":
                    raise ValueError("Another robot run is active")
                astra.start(body)
                self.respond(state())
                return
            if path == "/api/astra/stop":
                astra.stop()
                self.respond(state())
                return
            if path == "/api/run":
                runner.start(body, self.client_address[0])
                self.respond(state())
                return
            if path == "/api/run/stop":
                with lock:
                    armed = execution.snapshot(mapper)["state"] == "active"
                    if armed:
                        execution.stop(mapper)
                if not armed:
                    runner.interrupt()
                self.respond(state())
                return
            with lock:
                if path == "/api/execution/check":
                    if not isinstance(body, dict) or set(body) != {"remaining_path"}:
                        raise ValueError("Use {remaining_path}")
                    points = execution.parse_path(mapper, body["remaining_path"])
                    reason = None
                    if time.monotonic()-mapper.updated_mono > 1.5 or time.time()-mapper.updated_at > 1.5:
                        reason = "camera_stale"
                    elif mapper.plane is None:
                        reason = "floor_unavailable"
                    cell = None
                    if reason is None:
                        reason, cell = execution.path_problem(mapper, points)
                    self.respond({"clear": reason is None, "reason": reason, "cell": cell,
                                  "sequence": mapper.frame, "frame": "camera_ground_local"})
                    return
                elif path == "/api/execution":
                    execution.start(mapper, body)
                elif path == "/api/execution/update":
                    execution.refresh(mapper, body)
                elif path == "/api/execution/finish":
                    execution.finish(mapper, body)
                elif path == "/api/execution/stopped":
                    execution.acknowledge(mapper, body)
                elif path == "/api/execution/stop":
                    if not isinstance(body, dict) or set(body) != {"execution_id"}:
                        raise ValueError("Use {execution_id}")
                    execution.matching(body["execution_id"])
                    execution.stop(mapper)
                elif path == "/api/goal":
                    if not isinstance(body, dict) or set(body) - {"x", "z", "goal_id", "frame"}:
                        raise ValueError("Use {x, z, goal_id (optional), frame (optional)}")
                    if body.get("frame", "camera_ground_local") != "camera_ground_local":
                        raise ValueError("Only camera_ground_local goals are supported")
                    point = mapper.point({k: body[k] for k in ("x", "z") if k in body})
                    goal_id = body.get("goal_id", str(uuid.uuid4()))
                    if not isinstance(goal_id, str) or not 1 <= len(goal_id) <= 128:
                        raise ValueError("goal_id must be a nonempty string, at most 128 characters")
                    mapper.goal = point
                    mapper.goal_id = goal_id
                    mapper.goal_received_at = time.time()
                    mapper.mode = "point"
                    mapper.active_frontier = None
                elif path == "/api/explore":
                    if not isinstance(body, dict) or set(body) - {"enabled"} or not isinstance(body.get("enabled", True), bool):
                        raise ValueError("Use {enabled: true} or {enabled: false}")
                    mapper.mode = "explore" if body.get("enabled", True) else "paused"
                    mapper.goal = None
                    mapper.goal_id = None
                    mapper.goal_received_at = None
                    mapper.active_frontier = None
                elif path == "/api/start":
                    mapper.start = mapper.point(body)
                elif path == "/api/clear-goal":
                    mapper.goal = None
                    mapper.goal_id = None
                    mapper.goal_received_at = None
                    mapper.mode = "point"
                elif path == "/api/reset":
                    mapper.reset()
                elif path == "/api/config":
                    new = configure(mapper.config, body)
                    saved = {k: getattr(new, k) for k in body}
                    previous = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
                    tmp = SETTINGS.with_suffix(".tmp")
                    tmp.write_text(json.dumps({**previous, **saved}, indent=2)+"\n")
                    os.replace(tmp, SETTINGS)
                    mapper.set_config(body)
                else:
                    self.respond({"error": "Not found"}, status=404)
                    return
                if not path.startswith("/api/execution"):
                    mapper.replan()
                execution.evaluate(mapper)
            self.respond(state())
        except RunRefused as exc:
            self.respond({"error": str(exc)}, status=403)
        except GuardConflict as exc:
            self.respond({"error": str(exc)}, status=409)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.respond({"error": str(exc)}, status=400)
        except OSError:
            logging.exception("Settings write failed")
            self.respond({"error": "Could not save settings"}, status=500)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=guard_worker, daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    logging.info("Planner ready http://%s:%s (no movement interface)", args.host, args.port)
    httpd.serve_forever()
