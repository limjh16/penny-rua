import argparse
import asyncio
import contextlib
import sys
import time

sys.path.insert(0, "/home/bb/penny-rua")
sys.path.insert(0, "/home/bb/jetson-nav")


class FrontCleared(Exception):
    pass


async def retreat_until_clear(job, produce, distance, ready=lambda: True):
    from forward_pipeline import http
    corridor = [[0., .05], [0., distance]]

    async def front_clear():
        clear_since = None
        while True:
            snapshot = await asyncio.to_thread(http, "/api/execution/check", {"remaining_path": corridor})
            if snapshot["clear"]:
                now = time.monotonic()
                if clear_since is None:
                    clear_since = now
                elif now-clear_since >= .3 and ready():
                    return
            else:
                clear_since = None
            if not snapshot["clear"] and snapshot["reason"] not in ("trajectory_blocked", "trajectory_unknown"):
                raise RuntimeError("Front observation unavailable: "+str(snapshot["reason"]))
            await asyncio.sleep(.1)

    snapshot = await asyncio.to_thread(http, "/api/execution/check", {"remaining_path": corridor})
    if not snapshot["clear"] and snapshot["reason"] not in ("trajectory_blocked", "trajectory_unknown"):
        raise RuntimeError("Front observation unavailable: "+str(snapshot["reason"]))
    motion = asyncio.create_task(produce())
    watcher = asyncio.create_task(front_clear())
    try:
        done, _ = await asyncio.wait((motion, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            await watcher
            raise FrontCleared()
        await motion
    finally:
        motion.cancel()
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(motion, watcher, return_exceptions=True)


async def main(args):
    if not args.live:
        print("Use --live --count N for finite backward strokes, or --live --until-front-clear.")
        return
    from hebbian_rua import RuaClient
    from hebbian_rua.client.contract.server_api import ArmMode
    from forward_pipeline import home_before_forward
    from stream_back import stream_backward

    async with RuaClient("http://127.0.0.1:8792") as client, client.session(record=False):
        if (await client.state()).robot != "so101-5B90101464":
            raise RuntimeError("Wrong robot")
        arm = client.arm("arm")
        state = await arm.state()
        if state.fault or state.active_trip or state.mode == ArmMode.moving:
            raise RuntimeError("Arm is busy or has a fault/trip")
        if state.mode != ArmMode.holding:
            if not args.enable or state.mode != ArmMode.disabled:
                raise RuntimeError("Arm must be holding; use --enable to enable from disabled")
            result = await arm.enable(expected_revision=state.revision)
            if not result.completed:
                raise RuntimeError(f"RUA refused enable: {result}")
        await home_before_forward(arm)
        print("STATUS: backing_up", flush=True)
        guard = None
        if args.until_front_clear:
            async def guard(job, produce):
                await retreat_until_clear(job, produce, args.distance)
        try:
            await stream_backward(args.count, guard_job=guard, continuous=args.until_front_clear, toward=args.toward)
            print("Backward motion completed", flush=True)
        except FrontCleared:
            print("Front clear; backward job canceled and arm holding", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--enable", action="store_true")
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--until-front-clear", action="store_true")
    parser.add_argument("--toward", choices=("left", "right"), default="left",
                        help="left: reverse of the tuned stroke; right: its mirror image")
    parser.add_argument("--distance", type=float, default=.3)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    if not .3 <= args.distance <= 1.:
        parser.error("front lookahead must be between 0.3 and 1.0 metres")
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        print("Backward run stopped", flush=True)
