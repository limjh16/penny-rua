import argparse
import collections
import contextlib
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

DIRECTORY = Path.home() / ".local/state/penny-astra"
LOG = DIRECTORY / "run.json"
RUNNER = "/home/bb/penny-motion/forward-test"


def running_process(pid):
    try:
        command = Path(f"/proc/{int(pid)}/cmdline").read_bytes().split(b"\0")
        return os.fsencode(Path(__file__).resolve()) in command
    except (OSError, TypeError, ValueError):
        return False


def snapshot():
    try:
        value = json.loads(LOG.read_text())
        if value.get("state") == "running" and not running_process(value.get("pid")):
            value.update(state="finished", phase="interrupted")
        return value
    except (OSError, ValueError):
        return {"state": "idle", "phase": None, "output": []}


def stop_run():
    value = snapshot()
    if value.get("state") == "running" and running_process(value.get("pid")):
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(value["pid"]), signal.SIGINT)


class RunLog:
    def __init__(self, args):
        self.lines = collections.deque(maxlen=200)
        self.value = {"state": "running", "phase": "starting", "pid": os.getpid(),
                      "mission": args.mission,
                      "tool": args.tool, "direction": args.direction, "count": args.count, "until_front_clear": args.until_front_clear,
                      "model": args.model, "reason": args.reason,
                      "on_obstacle": args.on_obstacle, "usage": json.loads(args.usage),
                      "started_at": time.time(), "ended_at": None, "exit_code": None}

    def write(self):
        self.value["output"] = list(self.lines)
        temporary = LOG.with_name(f"run.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(self.value))
        temporary.replace(LOG)

    def line(self, line):
        line = line.rstrip()[:2000]
        if not line:
            return
        if line.startswith("STATUS: "):
            self.value["phase"] = line[8:]
        elif line.startswith(("STOP / REPLAN:", "Blocked again")):
            self.value["phase"] = "waiting"
        elif line.startswith("Lane clear"):
            self.value["phase"] = "clearing"
        self.lines.append(time.strftime("%H:%M:%S ") + line)
        self.write()
        with contextlib.suppress(OSError):
            print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--mission", default="")
    parser.add_argument("--usage", default="{}")
    parser.add_argument("--tool", choices=("run_forward", "run_backward"), default="run_forward")
    parser.add_argument("--direction", choices=("left", "right"), default="left")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--until-front-clear", action="store_true")
    parser.add_argument("--on-obstacle", choices=("wait", "backward", "stop"), default="wait")
    args = parser.parse_args()
    DIRECTORY.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (DIRECTORY / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("An Astra run is already active")
        log = RunLog(args)
        child = None
        stopped = False
        signalled_at = None

        def interrupt(signum, frame):
            nonlocal stopped, signalled_at
            stopped = True
            if child is not None and child.poll() is None:
                now = time.monotonic()
                if signalled_at is not None and now-signalled_at < 5:
                    return
                signalled_at = now
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGINT)

        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, interrupt)
        if args.mission:
            log.line(f"Mission: {args.mission}")
        log.line(f"{args.model}: {args.reason}")
        log.line(f"Policy: {args.tool} {args.direction}; on obstacle: {args.on_obstacle}" if args.tool == "run_forward" else f"Policy: backward {args.direction}; {'until front clear' if args.until_front_clear else str(args.count)+' strokes'}")
        code = 1
        try:
            if stopped:
                code = 130
            else:
                command = [RUNNER, "--live", "--enable", "--continuous", "--on-obstacle", args.on_obstacle, "--toward", args.direction]
                if args.tool == "run_backward":
                    command = ["/home/bb/penny-motion/backward", "--live", "--enable", "--count", str(args.count), "--toward", args.direction]
                    if args.until_front_clear:
                        command.append("--until-front-clear")
                child = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", start_new_session=True,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
                if stopped:
                    interrupt(signal.SIGINT, None)
                for line in child.stdout:
                    log.line(line)
                code = child.wait()
        finally:
            if child is not None and child.poll() is None:
                interrupt(signal.SIGINT, None)
                code = child.wait()
            phase = "stopped" if stopped or code in (2, 130, -signal.SIGINT) else "completed" if code == 0 else "failed"
            log.value.update(state="finished", phase=phase, ended_at=time.time(), exit_code=code)
            log.line(f"Astra run {phase} (exit {code})")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
