import math
import time
import uuid

class GuardConflict(ValueError):
    pass


class ExecutionGuard:
    def __init__(self):
        self.current = None

    @staticmethod
    def parse_path(mapper, value):
        if not isinstance(value, list) or not 2 <= len(value) <= 1000:
            raise ValueError("remaining_path must contain 2..1000 [x,z] points")
        points = []
        for pair in value:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Use remaining_path: [[x,z], ...] in camera_ground_local")
            points.append(mapper.point({"x": pair[0], "z": pair[1]}))
        if sum(math.dist(a, b) for a, b in zip(points, points[1:])) > 30:
            raise ValueError("Remaining path is too long")
        if math.dist(points[0], mapper.start) > max(.15, 2*mapper.config.resolution):
            raise ValueError("Remaining path must begin at the current planning start")
        return points

    def start(self, mapper, body):
        if not isinstance(body, dict) or set(body) != {"goal_id", "sequence", "config_version", "remaining_path"}:
            raise ValueError("Use {goal_id, sequence, config_version, remaining_path}")
        if self.current and self.current["state"] == "active":
            raise GuardConflict("An execution is active; finish or stop it first")
        if self.current and self.current["state"] == "stopped" and not self.current["executor_stop_acknowledged"]:
            raise GuardConflict("Executor must acknowledge the previous stopped job before rearming")
        self._check_reference(mapper, body)
        if mapper.snapshot()["plan"]["status"] != "ready":
            raise GuardConflict("A fresh ready plan is required before starting execution")
        path = self.parse_path(mapper, body["remaining_path"])
        self.current = {"execution_id": str(uuid.uuid4()), "goal_id": body["goal_id"],
                        "config_version": mapper.config_version, "state": "active",
                        "reason": None, "remaining_path": path, "updated_mono": time.monotonic(),
                        "started_at": time.time(), "stopped_at": None, "stop_sequence": None,
                        "executor_stop_acknowledged": False, "stop_detail": None}
        return self.snapshot(mapper)

    @staticmethod
    def _check_reference(mapper, body):
        if not isinstance(body.get("goal_id"), str) or body["goal_id"] != mapper.goal_id:
            raise GuardConflict("Goal has changed; query a new plan")
        if isinstance(body.get("sequence"), bool) or not isinstance(body.get("sequence"), int):
            raise ValueError("sequence must be an integer from the planner response")
        if not 0 < body["sequence"] <= mapper.frame:
            raise GuardConflict("Invalid source sequence")
        if isinstance(body.get("config_version"), bool) or body.get("config_version") != mapper.config_version:
            raise GuardConflict("Configuration changed; query a new plan")

    def matching(self, execution_id):
        if not self.current or execution_id != self.current["execution_id"]:
            raise GuardConflict("Execution ID does not match")
        return self.current

    def refresh(self, mapper, body):
        if not isinstance(body, dict) or set(body) != {"execution_id", "remaining_path"}:
            raise ValueError("Use {execution_id, remaining_path}")
        item = self.matching(body["execution_id"])
        self.evaluate(mapper)
        if item["state"] != "active":
            return self.snapshot(mapper)
        path = self.parse_path(mapper, body["remaining_path"])
        item["remaining_path"] = path
        item["updated_mono"] = time.monotonic()
        return self.snapshot(mapper)

    def stop(self, mapper, reason="requested_stop"):
        item = self.current
        if item and item["state"] == "active":
            item.update(state="stopped", reason=reason, stopped_at=time.time(), stop_sequence=mapper.frame)

    def finish(self, mapper, body):
        if not isinstance(body, dict) or set(body) != {"execution_id"}:
            raise ValueError("Use {execution_id}")
        item = self.matching(body["execution_id"])
        self.evaluate(mapper)
        if item["state"] == "active":
            item["state"] = "finished"
        return self.snapshot(mapper)

    def acknowledge(self, mapper, body):
        if not isinstance(body, dict) or set(body) != {"execution_id"}:
            raise ValueError("Use {execution_id}")
        item = self.matching(body["execution_id"])
        if item["state"] != "stopped":
            raise GuardConflict("There is no latched stop to acknowledge")
        item["executor_stop_acknowledged"] = True
        return self.snapshot(mapper)

    @staticmethod
    def path_problem(mapper, path):
        cells = []
        for a, b in zip(path, path[1:]):
            segment_start = len(cells)
            r = mapper.config.resolution
            ax, az = (a[0]+mapper.config.width_m/2)/r, a[1]/r
            dx, dz = (b[0]-a[0])/r, (b[1]-a[1])/r
            x, z = math.floor(ax), math.floor(az)
            sx, sz = (1 if dx > 0 else -1), (1 if dz > 0 else -1)
            tx = ((x+1-ax)/dx if dx > 0 else (ax-x)/-dx) if dx else math.inf
            tz = ((z+1-az)/dz if dz > 0 else (az-z)/-dz) if dz else math.inf
            dtx, dtz = (1/abs(dx) if dx else math.inf), (1/abs(dz) if dz else math.inf)
            cells.append((x, z))
            for _ in range(math.ceil(abs(dx)+abs(dz))+4):
                if min(tx, tz) > 1+1e-9:
                    break
                if math.isclose(tx, tz, abs_tol=1e-9):
                    cells.extend([(x+sx, z), (x, z+sz)])
                    x, z = x+sx, z+sz
                    tx, tz = tx+dtx, tz+dtz
                elif tx < tz:
                    x, tx = x+sx, tx+dtx
                else:
                    z, tz = z+sz, tz+dtz
                cells.append((x, z))
            if not dx and math.isclose(ax, round(ax), abs_tol=1e-9):
                cells.extend((x-1, z) for x, z in cells[segment_start:])
            if not dz and math.isclose(az, round(az), abs_tol=1e-9):
                cells.extend((x, z-1) for x, z in cells[segment_start:])
        for x, z in cells:
            if not (0 <= x < mapper.w and 0 <= z < mapper.h):
                return "trajectory_outside_grid", [x, z]
            value = mapper.grid[z, x]
            if value in (2, 3):
                return "trajectory_blocked", [x, z]
            if value not in (1, 4):
                return "trajectory_unknown", [x, z]
        return None, None

    def evaluate(self, mapper):
        item = self.current
        if not item or item["state"] != "active":
            return
        reason = None
        if mapper.goal_id != item["goal_id"] or mapper.goal is None:
            reason = "goal_changed"
        elif mapper.config_version != item["config_version"]:
            reason = "configuration_changed"
        elif time.monotonic()-mapper.updated_mono > 1.5 or time.time()-mapper.updated_at > 1.5:
            reason = "camera_stale"
        elif mapper.plane is None:
            reason = "floor_unavailable"
        elif time.monotonic()-item["updated_mono"] > .6:
            reason = "execution_update_stale"
        else:
            reason, cell = self.path_problem(mapper, item["remaining_path"])
            item["stop_detail"] = {"cell": cell} if cell else None
        if reason:
            self.stop(mapper, reason)

    def snapshot(self, mapper):
        self.evaluate(mapper)
        if not self.current:
            return {"state": "idle", "execution_id": None, "stop_required": False,
                    "executor_connected": False, "automatic_restart": False}
        item = self.current
        return {k: v for k, v in item.items() if k != "updated_mono"} | {
            "stop_required": item["state"] == "stopped", "automatic_restart": False,
            "executor_connected": item["state"] == "active" and time.monotonic()-item["updated_mono"] <= .6,
            "update_deadline_s": .6, "sequence": mapper.frame, "frame": "camera_ground_local",
            "stop_transport": "executor_must_cancel_rua_job",
            "requires_replan": item["state"] == "stopped"}
