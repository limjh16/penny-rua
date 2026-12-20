import collections
import contextlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from astra_forward import MODEL
from astra_run import snapshot as recorded_snapshot, stop_run as stop_recorded_run


class AstraLauncher:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.lines = collections.deque(maxlen=200)
        self.info = {"state": "idle", "phase": None, "output": []}

    def start(self, body):
        if not isinstance(body, dict) or set(body) != {"mission"}:
            raise ValueError("Supply a mission")
        mission = body["mission"]
        if not isinstance(mission, str) or not 1 <= len(mission.strip()) <= 2000:
            raise ValueError("Enter a mission of 1–2000 characters")
        with self.lock:
            if self.process is not None or recorded_snapshot().get("state") == "running":
                raise ValueError("An Astra mission is already running")
            self.lines.clear()
            self.info = {"state": "running", "phase": "interpreting", "model": MODEL,
                         "mission": mission.strip(), "reason": None, "started_at": time.time(),
                         "ended_at": None, "exit_code": None}
            try:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", str(Path(__file__).with_name("astra_forward.py")),
                     "--live", "--", mission.strip()],
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", start_new_session=True,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
            except OSError:
                self.info.update(state="finished", phase="failed", ended_at=time.time())
                raise
            threading.Thread(target=self._follow, args=(self.process,), daemon=True).start()

    def _follow(self, process):
        for raw in process.stdout:
            line = raw.rstrip()[:2000]
            if not line:
                continue
            with self.lock:
                self.lines.append(time.strftime("%H:%M:%S ") + line)
                if line.startswith("STATUS: "):
                    self.info["phase"] = line[8:]
                elif line.startswith(("STOP / REPLAN:", "Blocked again")):
                    self.info["phase"] = "waiting"
                elif line.startswith("Lane clear"):
                    self.info["phase"] = "clearing"
                elif line.startswith("{"):
                    with contextlib.suppress(ValueError, KeyError, TypeError):
                        decision = json.loads(line)
                        if decision["tool"] in ("run_forward", "run_backward"):
                            self.info.update(decision["arguments"])
                            self.info.update(tool=decision["tool"], phase="starting", usage=decision.get("usage", {}))
        code = process.wait()
        with self.lock:
            self.process = None
            phase = "stopped" if code in (2, 130, -signal.SIGINT) else "completed" if code == 0 else "failed"
            self.info.update(state="finished", phase=phase, ended_at=time.time(), exit_code=code)

    def stop(self):
        with self.lock:
            process = self.process
            if process is not None:
                self.info["phase"] = "stopping"
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
        stop_recorded_run()

    def snapshot(self):
        recorded = recorded_snapshot()
        with self.lock:
            if self.process is not None or self.info.get("started_at", 0) > recorded.get("started_at", 0):
                return {**self.info, "output": list(self.lines)}
        return recorded
