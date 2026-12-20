import collections
import ipaddress
import os
import signal
import subprocess
import threading
import time

SCRIPT = "/home/bb/penny-motion/forward-test"
ALLOWED = [ipaddress.ip_network("0.0.0.0/0")]
CHECK_TIMEOUT_S = 90
OWNER_TIMEOUT_S = 3.


POLICIES = ("wait", "avoid", "stop")


class RunRefused(ValueError):
    pass


class ForwardRunner:
    def __init__(self, script=SCRIPT, timeout=CHECK_TIMEOUT_S, owner_timeout=OWNER_TIMEOUT_S):
        self.script, self.timeout, self.owner_timeout = script, timeout, owner_timeout
        self.lock = threading.Lock()
        self.process = None
        self.lines = collections.deque(maxlen=60)
        self.info = {"state": "idle", "mode": None, "phase": None, "exit_code": None, "started_at": None}
        self.owner, self.owner_seen = None, 0.

    def authorize(self, address):
        if not any(ipaddress.ip_address(address) in n for n in ALLOWED):
            raise RunRefused("Live runs are not accepted from this network")

    def touch(self, address):
        if address == self.owner:
            self.owner_seen = time.monotonic()

    def _watch_owner(self, process):
        while self.process is process:
            if time.monotonic()-self.owner_seen > self.owner_timeout:
                self.lines.append("Browser connection lost: stopping")
                self.interrupt()
                return
            time.sleep(.1)

    def start(self, body, address):
        if not isinstance(body, dict) or set(body) - {"live", "confirmed", "on_obstacle"} or not isinstance(body.get("live"), bool):
            raise RunRefused("Use {live, confirmed, on_obstacle}")
        live, policy = body["live"], body.get("on_obstacle", "wait")
        if policy not in POLICIES:
            raise RunRefused("on_obstacle must be wait, avoid or stop")
        with self.lock:
            if live:
                self.authorize(address)
                if body.get("confirmed") is not True:
                    raise RunRefused("Confirm the lane is clear and the cutoff is staffed")
            if self.process is not None:
                raise RunRefused("A run is already in progress")
            self.lines.clear()
            self.process = subprocess.Popen(
                [self.script] + (["--live", "--continuous", "--on-obstacle", policy] if live else []), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
            self.info = {"state": "running", "mode": "live" if live else "check", "phase": "starting",
                         "exit_code": None, "started_at": time.time()}
            threading.Thread(target=self._follow, args=(self.process, live), daemon=True).start()
            if live:
                self.owner, self.owner_seen = address, time.monotonic()
                threading.Thread(target=self._watch_owner, args=(self.process,), daemon=True).start()

    def _follow(self, process, live):
        timer = threading.Timer(self.timeout, self.interrupt)
        timer.daemon = True
        if not live:
            timer.start()
        for line in process.stdout:
            line = line.rstrip()[:500]
            if line.startswith("STATUS: "):
                self.info["phase"] = line[8:]
            else:
                self.lines.append(line)
        code = process.wait()
        timer.cancel()
        with self.lock:
            self.process = None
            self.info.update(state="finished", exit_code=code)

    def interrupt(self):
        with self.lock:
            if self.process is not None:
                try:
                    os.killpg(self.process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass

    def snapshot(self):
        return {**self.info, "output": list(self.lines)}
