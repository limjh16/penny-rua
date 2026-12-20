import os
import tempfile
import time
import unittest
from pathlib import Path

from forward_run import ForwardRunner, RunRefused


class ForwardRunTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def runner(self, text, **kw):
        script = Path(self.dir.name)/"script"
        script.write_text("#!/bin/sh\n"+text)
        os.chmod(script, 0o700)
        return ForwardRunner(str(script), **kw)

    def finish(self, r):
        end = time.monotonic()+5
        while r.snapshot()["state"] == "running" and time.monotonic() < end:
            time.sleep(.02)
        return r.snapshot()

    def test_live_requires_link_and_confirmation(self):
        r = self.runner("echo args:$@\n")
        good = {"live": True, "confirmed": True}
        for body, address in (({"live": True}, "192.168.55.22"),
                              ({**good, "confirmed": False}, "192.168.55.22")):
            with self.assertRaises(RunRefused):
                r.start(body, address)
            self.assertEqual(r.snapshot()["state"], "idle")
        r.start(good, "192.168.55.22")
        self.assertEqual(self.finish(r)["output"], ["args:--live --continuous --on-obstacle wait"])
        with self.assertRaises(RunRefused):
            r.start({**good, "on_obstacle": "--enable"}, "192.168.55.22")

    def test_live_run_outlasts_timeout_but_not_lost_browser(self):
        r = self.runner("trap 'exit 9' INT\nwhile :; do sleep .05; done\n", timeout=.1, owner_timeout=.5)
        r.start({"live": True, "confirmed": True}, "192.168.55.22")
        for _ in range(12):
            time.sleep(.1)
            r.touch("192.168.55.22")
            r.touch("127.0.0.1")
        self.assertEqual(r.snapshot()["state"], "running")
        for _ in range(12):
            time.sleep(.1)
            r.touch("127.0.0.1")
        self.assertEqual(self.finish(r)["exit_code"], 9)

    def test_check_is_never_live(self):
        r = self.runner("echo args:$@\nexit 3\n")
        r.start({"live": False}, "10.0.0.1")
        s = self.finish(r)
        self.assertEqual((s["output"], s["exit_code"]), (["args:"], 3))

    def test_single_run_and_interrupt(self):
        r = self.runner("trap 'echo cancelled; exit 9' INT\necho up\nwhile :; do sleep .05; done\n")
        r.start({"live": False}, "127.0.0.1")
        with self.assertRaises(RunRefused):
            r.start({"live": False}, "127.0.0.1")
        while not r.snapshot()["output"]:
            time.sleep(.02)
        r.interrupt()
        s = self.finish(r)
        self.assertEqual((s["state"], s["exit_code"], s["output"][-1]), ("finished", 9, "cancelled"))


if __name__ == "__main__":
    unittest.main()
