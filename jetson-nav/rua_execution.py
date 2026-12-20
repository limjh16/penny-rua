import asyncio
import contextlib
import inspect
import json
import urllib.request


class ReplanRequired(RuntimeError):
    def __init__(self, reason, stop_error=None):
        super().__init__(reason if stop_error is None else f"{reason}; RUA stop failed: {stop_error}")
        self.reason, self.stop_error = reason, stop_error


class GuardedExecution:
    def __init__(self, *, base_url="http://127.0.0.1:8080"):
        self.base_url = base_url.rstrip("/")

    async def request(self, path, data=None):
        def send():
            kwargs = {} if data is None else {"data": json.dumps(data).encode(),
                                              "headers": {"Content-Type": "application/json"}}
            req = urllib.request.Request(self.base_url+path, **kwargs)
            with urllib.request.urlopen(req, timeout=.3) as response:
                return json.load(response)
        return await asyncio.to_thread(send)

    @staticmethod
    async def remaining(provider):
        value = provider()
        if inspect.isawaitable(value):
            return await asyncio.wait_for(value, timeout=.15)
        return value

    async def run(self, *, goal_id, motion, stop, remaining_path):
        plan = await self.request("/api/plan")
        if plan["goal_id"] != goal_id or plan["status"] != "ready":
            raise ReplanRequired("No matching fresh ready plan")
        initial_path = await self.remaining(remaining_path)
        result = await self.request("/api/execution", {
            "goal_id": goal_id, "sequence": plan["sequence"],
            "config_version": plan["config_version"], "remaining_path": initial_path})
        guard = result["execution"]
        execution_id = guard["execution_id"]
        if guard["stop_required"]:
            stop_error = None
            try:
                await asyncio.wait_for(stop(), timeout=2.)
                await self.request("/api/execution/stopped", {"execution_id": execution_id})
            except Exception as failure:
                stop_error = str(failure)
            raise ReplanRequired(guard["reason"], stop_error)

        async def monitor():
            while True:
                path = await self.remaining(remaining_path)
                result = await self.request("/api/execution/update", {
                    "execution_id": execution_id, "remaining_path": path})
                state = result["execution"]
                if state["execution_id"] != execution_id or state["state"] != "active":
                    raise ReplanRequired(state.get("reason") or "Execution guard disconnected")
                await asyncio.sleep(.1)

        producer = asyncio.create_task(motion())
        watcher = asyncio.create_task(monitor())
        try:
            done, _ = await asyncio.wait((producer, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                await watcher
                raise ReplanRequired("Execution guard ended")
            outcome = await producer
            result = await self.request("/api/execution/finish", {"execution_id": execution_id})
            if result["execution"]["stop_required"]:
                raise ReplanRequired(result["execution"]["reason"])
            return outcome
        except BaseException as exc:
            producer.cancel()
            stop_error = None
            try:
                await asyncio.wait_for(stop(), timeout=2.)
            except Exception as failure:
                stop_error = str(failure)
            with contextlib.suppress(Exception):
                await self.request("/api/execution/stop", {"execution_id": execution_id})
                if stop_error is None:
                    await self.request("/api/execution/stopped", {"execution_id": execution_id})
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise ReplanRequired(getattr(exc, "reason", str(exc)), stop_error) from exc
        finally:
            producer.cancel()
            watcher.cancel()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.gather(producer, watcher, return_exceptions=True), timeout=.5)
