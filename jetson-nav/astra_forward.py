#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.error
import urllib.request

MODEL = "gpt-6.3-astra"
RUNNER = "/home/bb/penny-motion/forward-test"
INSTRUCTIONS = """You orchestrate a mapless skateboard with an SO-101 arm.
Translate the user's task into one long-running motion policy.
Prefer continuous movement, never one tool call per push or small stroke batches.
The existing local executor handles pushing, front-obstacle detection, RUA job
cancellation, waiting, and automatic resumption when the lane is clear for 2 s.
Normal obstacles do not need another model decision. The standard behavior is to
keep moving forward and, when blocked, back up and steer around the obstacle, then
carry on forward: run_forward with on_obstacle=backward. The local executor sees
which side the obstacle is on and picks the directions by itself. Use it unless the user asks for
something else. Choose on_obstacle=wait only if they ask to wait or pause when
blocked, and on_obstacle=stop only if they ask to end the run at an obstacle.
Use run_backward for an explicit backward task. It reverses the calibrated
forward arm stroke. Set until_front_clear=true to retreat until the local front
checker reports clear; otherwise choose a finite stroke count. Counts are strokes,
not measured distance. There is no odometry or arrival detection.
Every stroke drifts to one side: direction=left or right, forward or backward.
Use left unless the user asks for right. This is a gentle drift, not a turn by a
set angle.
Call one appropriate tool. Keep the reason to one short sentence.
"""
TOOLS = [{
    "type": "function", "name": "run_forward", "strict": True,
    "description": "Run continuous forward pushes until stopped. On an obstacle choose wait to pause/resume, backward to back up, steer around it and resume forward, or stop to end the run. The local executor handles this without further model calls.",
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "direction": {"type": "string", "enum": ["left", "right"]},
            "on_obstacle": {"type": "string", "enum": ["wait", "backward", "stop"]},
            "reason": {"type": "string"},
        },
        "required": ["direction", "on_obstacle", "reason"],
    },
}, {
    "type": "function", "name": "run_backward", "strict": True,
    "description": "Move backward using reversed calibrated push strokes. Run a finite count or retreat continuously until the front clears. The local executor handles cancellation; no per-stroke model calls are needed.",
    "parameters": {
        "type": "object", "additionalProperties": False,
        "properties": {
            "direction": {"type": "string", "enum": ["left", "right"]},
            "count": {"type": "integer", "minimum": 1},
            "until_front_clear": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["direction", "count", "until_front_clear", "reason"],
    },
}]


def model_request(mission, model=MODEL):
    return {
        "model": model, "instructions": INSTRUCTIONS,
        "input": [{"role": "user", "content": mission}],
        "tools": TOOLS, "tool_choice": "required", "parallel_tool_calls": False,
        "reasoning": {"effort": "low"}, "max_output_tokens": 1200,
        "store": False,
    }


def parse_action(response):
    if response.get("status") != "completed":
        raise ValueError("Model response did not complete; no motion started")
    calls = [x for x in response.get("output", []) if x.get("type") == "function_call"]
    if len(calls) != 1 or calls[0].get("name") not in ("run_forward", "run_backward"):
        raise ValueError("Expected one motion tool call; no motion started")
    tool = calls[0]["name"]
    action = json.loads(calls[0]["arguments"])
    if not isinstance(action, dict) or not isinstance(action.get("reason"), str):
        raise ValueError("Invalid motion policy; no motion started")
    if tool == "run_forward":
        valid = set(action) == {"direction", "on_obstacle", "reason"} and action["on_obstacle"] in ("wait", "backward", "stop")
    else:
        valid = (set(action) == {"direction", "count", "until_front_clear", "reason"}
                 and isinstance(action["count"], int) and not isinstance(action["count"], bool)
                 and action["count"] > 0 and isinstance(action["until_front_clear"], bool))
    if not valid or action["direction"] not in ("left", "right"):
        raise ValueError("Invalid motion tool arguments; no motion started")
    action["tool"] = tool
    return action


def choose_policy(mission, model=MODEL):
    credentials = Path.home() / ".config/penny-astra/credentials.json"
    saved = json.loads(credentials.read_text()) if credentials.exists() else {}
    key = saved.get("api_key") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Configure ~/.config/penny-astra/credentials.json or set OPENAI_API_KEY")
    base_url = (saved.get("base_url") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
    request = urllib.request.Request(
        base_url + "/responses",
        data=json.dumps(model_request(mission, model)).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenAI returned HTTP {exc.code}; no motion started") from None
    return parse_action(result), result.get("usage", {})


def runner_command(action, host=None, model=MODEL, usage=None, mission=""):
    command = ["python3", "-u", "/home/bb/jetson-nav/astra_run.py",
               "--model", model, "--reason", action["reason"],
               "--usage", json.dumps(usage or {}, separators=(",", ":")),
               "--mission", mission,
               "--tool", action["tool"], "--direction", action["direction"]]
    if action["tool"] == "run_forward":
        command += ["--on-obstacle", action["on_obstacle"]]
    else:
        command += ["--count", str(action["count"])]
        if action["until_front_clear"]:
            command.append("--until-front-clear")
    if host:
        return ["ssh", "-tt", "-o", "ConnectTimeout=8", host, shlex.join(command)]
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="execute the model's continuous forward policy")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--host", default=None if Path(RUNNER).exists() else "bb@192.168.55.2")
    parser.add_argument("mission", nargs="?", default="Keep moving forward. If something gets in the way, back up and steer around it, then carry on forward.")
    args = parser.parse_args(argv)
    print(f"Asking {args.model} for one continuous-motion policy...", flush=True)
    action, usage = choose_policy(args.mission, args.model)
    print(json.dumps({"tool": action["tool"], "arguments": {k:v for k,v in action.items() if k != "tool"}, "usage": usage}), flush=True)
    if not args.live:
        print("Model check complete; no movement started. Add --live to execute.", flush=True)
        return 0
    print("Starting selected motion policy on the local executor. Ctrl-C stops the run.", flush=True)
    try:
        return subprocess.call(runner_command(action, args.host, args.model, usage, args.mission))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
