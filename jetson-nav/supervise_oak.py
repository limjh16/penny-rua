#!/usr/bin/env python3
import os
from pathlib import Path
import signal
import subprocess
import time


PROJECT = Path("/home/bb/jetson-nav")
CLOUD = Path("/dev/shm/oak-nav-bb/cloud.npz")
stopping = False


def stop_requested(_signum, _frame):
    global stopping
    stopping = True


def cloud_version():
    try:
        return CLOUD.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def terminate(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def main():
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop_requested)
    env = {**os.environ, "UV_PYTHON_DOWNLOADS": "never", "UV_PYTHON_PREFERENCE": "only-system",
           "PYTHONUNBUFFERED": "1"}
    while not stopping:
        version = cloud_version()
        started = last_frame = time.monotonic()
        has_frame = False
        print(time.strftime("%F %T"), "Starting OAK pipeline", flush=True)
        process = subprocess.Popen([
            "/home/bb/.local/bin/uv", "run", "--project", str(PROJECT), "--frozen", "--no-sync",
            "--python", "/usr/bin/python3", "python", "-u", "viewer.py",
        ], cwd=PROJECT, env=env, start_new_session=True)
        try:
            while not stopping and process.poll() is None:
                current = cloud_version()
                now = time.monotonic()
                if current is not None and current != version:
                    version, last_frame, has_frame = current, now, True
                if (has_frame and now-last_frame > 8) or (not has_frame and now-started > 25):
                    print(time.strftime("%F %T"), "No new point cloud; restarting OAK", flush=True)
                    break
                time.sleep(1)
        finally:
            terminate(process)
        if not stopping:
            print(time.strftime("%F %T"), "OAK exited; retrying in 3 seconds", flush=True)
            for _ in range(3):
                if stopping:
                    break
                time.sleep(1)


if __name__ == "__main__":
    main()
