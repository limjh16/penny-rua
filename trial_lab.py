"""Loopback trial notebook. No robot write API. Telemetry is opt-in per recording."""

import csv
import io
import json
import math
import re
import subprocess
import uuid
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "recordings" / "trials"
RUA = ROOT.parent / "rua/target/debug/rua"
SIM_LOCK = Lock()
COLUMNS = [
    "id",
    "utc",
    "source",
    "side",
    "carve",
    "forward_cm",
    "left_cm",
    "yaw_deg",
    "seconds",
    "floor",
    "notes",
    "sample_count",
]


def feedback():
    # Fixed local endpoint, read-only, no user-provided command or URL.
    out = subprocess.run(
        [str(RUA), "state", "--api-url", "http://127.0.0.1:8792"],
        capture_output=True,
        check=True,
        timeout=1.5,
    )
    state = json.loads(out.stdout)
    if state["robot"] != "so101-5B90101464":
        raise ValueError("Expected arm 3 on the local RUA server")
    arm = state["arms"][0]
    return {
        "robot": state["robot"],
        "mode": arm["mode"],
        "joints_deg": arm["measured_joints_degrees"],
        "gripper": arm["gripper_opening"],
        "sampled_ns": arm["sampled_unix_nano"],
        "tool_mm": arm["tool"]["position_mm"],
    }


def configured_board(dimensions):
    from dataclasses import replace

    from pennysim.flow import FLOW

    limits = {
        "length": (480, 700),
        "width": (120, 220),
        "wheelbase": (240, 440),
        "deck_top": (75, 125),
        "arm_x": (30, 150),
        "oak_x": (190, 340),
        "river_x": (-220, -95),
    }
    params = {}
    for key, value in dimensions.items():
        if value is None:
            continue
        if (
            key not in limits
            or type(value) not in (float, int)
            or not limits[key][0] <= value <= limits[key][1]
        ):
            raise ValueError(f"Check {key} in mm, expected {limits.get(key)}")
        params[key] = value / 1000
    pack = replace(
        FLOW.river,
        x=params.pop("river_x", FLOW.river.x),
        oak_x=params.pop("oak_x", FLOW.river.oak_x),
    )
    b = replace(FLOW, river=pack, **params)
    if (
        pack.oak_x > b.length / 2 + 0.01
        or pack.oak_x - b.arm_x < 0.105
        or pack.x + pack.size[0] / 2 + pack.plug_size[0] > b.arm_x - 0.055
        or b.wheelbase >= b.length - 0.060
    ):
        raise ValueError(
            "Inconsistent mounts or wheelbase. Check signed centre offsets."
        )
    return b


def store(data, sim):
    side, carve = data["side"], data["carve"]
    if side not in ("right", "left") or carve not in (-1, -0.5, 0, 0.5, 1):
        raise ValueError("Invalid stroke")
    record = {
        "side": side,
        "carve": carve,
        "source": "sim" if sim else "real",
        "notes": str(data.get("notes", ""))[:2000],
        "floor": str(data.get("floor", ""))[:100],
    }
    if sim:
        with SIM_LOCK:
            from pennysim.trials import preview

            record["dimensions_mm"] = data.get("dimensions_mm", {})
            board = configured_board(record["dimensions_mm"])
            result, _, _ = preview([(1 if side == "right" else -1, carve)], board)
            record.update(result, floor="MuJoCo")
    else:
        for key in ("seconds", "forward_cm", "left_cm", "yaw_deg"):
            n = data.get(key)
            if n is None and key in ("left_cm", "yaw_deg"):
                continue
            if (
                type(n) not in (int, float)
                or not math.isfinite(n)
                or (key == "seconds" and n <= 0)
            ):
                raise ValueError("Check " + key)
            record[key] = n
        for key in ("samples", "events"):
            if not isinstance(data.get(key, []), list):
                raise TypeError(key)
            record[key] = data.get(key, [])
        record["dimensions_mm"] = data.get("dimensions_mm", {})
        record["started_utc"] = data.get("started_utc")
        record["feedback_errors"] = data.get("feedback_errors", 0)
    record.update(
        utc=datetime.now(UTC).isoformat(),
        id=uuid.uuid4().hex,
        sample_count=len(record["samples"]),
    )
    DATA.mkdir(exist_ok=True, parents=True)
    temp = DATA / (record["id"] + ".tmp")
    temp.write_text(json.dumps(record, allow_nan=False, indent=1))
    temp.rename(temp.with_suffix(".json"))
    return record


def rows():
    return [
        {k: r.get(k) for k in COLUMNS}
        for r in sorted(
            (json.loads(p.read_text()) for p in DATA.glob("*.json")),
            key=lambda x: x["utc"],
            reverse=True,
        )
    ]


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, post):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or (
            post and self.headers.get("Origin") != "http://" + host
        ):
            return self.send_error(403)
        try:
            if post:
                if self.path == "/sample":
                    return self.send(feedback())
                if self.path not in ("/real", "/sim"):
                    return self.send_error(404)
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8_000_000:
                    return self.send_error(413)
                return self.send(
                    store(json.loads(self.rfile.read(size)), self.path == "/sim")
                )
            if self.path == "/":
                return self.send(
                    (ROOT / "trial_lab.html").read_bytes(), "text/html; charset=utf-8"
                )
            if self.path == "/runs":
                return self.send(rows())
            if self.path == "/preview.png":
                return self.send(
                    (ROOT / "results/river3.png").read_bytes(), "image/png"
                )
            if re.fullmatch("/[0-9a-f]{32}.json", self.path):
                return self.send((DATA / self.path[1:]).read_bytes())
            if self.path == "/trials.csv":
                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=COLUMNS)
                writer.writeheader()
                for r in rows():
                    for key in ("floor", "notes"):
                        if r[key].lstrip().startswith(("=", "+", "-", "@")):
                            r[key] = "'" + r[key]
                    writer.writerow(r)
                return self.send(buf.getvalue().encode(), "text/csv; charset=utf-8")
            self.send_error(404)
        except (
            OSError,
            subprocess.SubprocessError,
            KeyError,
            ValueError,
            TypeError,
            RuntimeError,
            AttributeError,
        ) as e:
            self.send({"error": str(e)}, code=422)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8814), Handler)
    print("Trial lab at http://127.0.0.1:8814/", flush=True)
    server.serve_forever()
