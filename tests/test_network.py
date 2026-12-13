"""Tests of the GUI used from another computer and without screen (docs/raspberry-pi.md).

    python tests/test_network.py
"""
import asyncio
import contextlib
import io
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "solver"))

import display  # noqa: E402
import main as gm  # noqa: E402
import utils  # noqa: E402
from ui import jobs, link  # noqa: E402
from ui.engine import CommandError, Engine  # noqa: E402
from ui.server import ALONE_S, IN_FLIGHT, _allowed, create_app  # noqa: E402


def wait_for(done, limit=10.0):
    t = time.monotonic()
    while time.monotonic() - t < limit:
        if done():
            return True
        time.sleep(0.02)
    return False


class TestAddresses(unittest.TestCase):

    def ok(self, host, origin=None, network=True):
        return _allowed({"host": host} | ({"origin": origin} if origin else {}), network)

    def test_local_network(self):
        with mock.patch("socket.gethostname", return_value="stewart"):
            for host in ("stewart.local:8770", "stewart:8770", "stewart.lan:8770", "192.168.1.40:8770",
                         "10.42.0.1:8770", "172.20.10.3:8770", "[fe80::1]:8770", "127.0.0.1:8770", "Stewart.local"):
                with self.subTest(host=host):
                    self.assertTrue(self.ok(host))
                    self.assertTrue(self.ok(host, f"http://{host}"))

    def test_other_pages_are_refused(self):
        self.assertFalse(self.ok("example.com"))
        self.assertFalse(self.ok("stewart.local.example.com:8770"))
        self.assertFalse(self.ok("8.8.8.8:8770"))
        self.assertFalse(self.ok(""))
        self.assertFalse(self.ok("[bad"))
        self.assertFalse(self.ok("192.168.1.40:8770", "http://example.com"))
        self.assertFalse(self.ok("192.168.1.40:8770", "http://192.168.1.66:8770"))
        self.assertFalse(self.ok("192.168.1.40:8770", "null"))

    def test_without_host_only_this_computer(self):
        self.assertTrue(self.ok("127.0.0.1:8770", "http://localhost:8770", network=False))
        self.assertFalse(self.ok("192.168.1.40:8770", network=False))
        self.assertFalse(self.ok("stewart.local:8770", network=False))


class TestWithoutScreen(unittest.TestCase):

    def test_display(self):
        with mock.patch.object(sys, "platform", "linux"):
            with mock.patch.dict(os.environ, clear=True):
                self.assertFalse(display.has_display())
                self.assertFalse(display.can_show_windows())
            with mock.patch.dict(os.environ, {"DISPLAY": ":0"}, clear=True):
                self.assertTrue(display.has_display())
        with mock.patch.object(cv2, "currentUIFramework", return_value=""):      # opencv-python-headless
            self.assertFalse(display.can_show_windows())

    def test_main_says_what_to_use(self):
        out = io.StringIO()
        with mock.patch.object(gm, "can_show_windows", return_value=False), mock.patch.object(sys, "argv", ["main.py"]), \
                mock.patch.object(gm, "run") as run, contextlib.redirect_stdout(out):
            self.assertEqual(gm.main(), 1)
        run.assert_not_called()
        self.assertIn("gui.py", out.getvalue())

    def test_tools_with_windows_are_refused(self):
        folder = Path(tempfile.mkdtemp())
        e = Engine(log_dir=folder, overrides_path=folder / "ui.json")
        e.windows = False
        e.start()
        self.addCleanup(e.close)
        for name in jobs.WINDOWED:
            self.assertRaises(CommandError, e.call, "job", {"name": name})
        self.assertTrue(wait_for(lambda: e.slow.get("windows") is False))


class TestLinuxDevices(unittest.TestCase):

    def opened(self, platform, works=True):
        """Backends tried by open_camera."""
        tried = []

        class Cap:
            def __init__(self, _id, backend):
                tried.append(backend)

            def isOpened(self):
                return works

            def set(self, *_):
                return True

            def read(self):
                return True, np.zeros((720, 1280, 3), np.uint8)

            def release(self):
                pass
        with mock.patch.object(cv2, "VideoCapture", Cap), mock.patch.object(sys, "platform", platform):
            try:
                utils.open_camera({})
            except RuntimeError:
                pass
        return tried

    def test_camera_backends(self):
        self.assertEqual(self.opened("linux"), [cv2.CAP_V4L2])
        self.assertEqual(self.opened("linux", works=False), [cv2.CAP_V4L2, cv2.CAP_ANY])
        self.assertEqual(self.opened("win32"), [cv2.CAP_MSMF])
        self.assertEqual(self.opened("darwin"), [cv2.CAP_ANY])

    def test_the_board_goes_first(self):
        def port(device, description, vid):
            return mock.Mock(device=device, description=description, manufacturer=None, vid=vid)
        ports = [port("/dev/ttyAMA10", "ttyAMA10", None), port("/dev/ttyUSB0", "USB2.0-Serial", 0x1A86)]
        with mock.patch.object(link.serial.tools.list_ports, "comports", return_value=ports):
            found = link.list_ports()
        self.assertEqual([(p["port"], p["arduino"]) for p in found], [("/dev/ttyUSB0", True), ("/dev/ttyAMA10", False)])


class TestServer(unittest.TestCase):
    """A real server, and a page that can stop answering."""

    def serve(self, network):
        import uvicorn
        folder = Path(tempfile.mkdtemp())
        self.e = Engine(log_dir=folder, overrides_path=folder / "ui.json")
        self.e.start()
        self.app = create_app(self.e, network)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="error",
                                               timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()

        def stop():
            server.should_exit = True
            thread.join(10)
            self.e.close()
        self.addCleanup(stop)
        self.assertTrue(wait_for(lambda: server.started))

    async def page(self, answer_s, silent_s=0.0):
        """Answers every message during answer_s, then stays connected without answering."""
        import websockets
        got = late = 0
        async with websockets.connect(f"ws://127.0.0.1:{self.port}/ws", max_size=None) as ws:
            end = time.monotonic() + answer_s
            while time.monotonic() < end:
                await ws.recv()
                await ws.send("ok")
                got += 1
            end = time.monotonic() + silent_s
            while (left := end - time.monotonic()) > 0:
                try:
                    await asyncio.wait_for(ws.recv(), left)
                    late += 1
                except asyncio.TimeoutError:
                    break
        return got, late

    def start_attempt(self):
        self.e.call("screen", {"name": "versus"})
        self.e.call("versus", {"where": "sim", "labels": ["a", "d"]})
        self.assertTrue(wait_for(lambda: (self.e.fast.get("versus") or {}).get("at_start")))
        self.e.call("versus_start", {})

    def state(self):
        return (self.e.fast.get("versus") or {}).get("state")

    def test_images_do_not_pile_up(self):
        self.serve(network=False)
        got, late = asyncio.run(self.page(1.0, 1.0))
        self.assertGreater(got, 15)
        self.assertLessEqual(late, IN_FLIGHT)

    def test_everything_stops_when_the_page_does_not_answer(self):
        self.serve(network=True)
        self.start_attempt()
        asyncio.run(self.page(ALONE_S + 1.5))
        self.assertIn(self.state(), ("COUNT", "RUN"))         # somebody is watching: it goes on
        asyncio.run(self.page(0.3, ALONE_S + 1.5))            # connected, but the Wi-Fi is gone
        self.assertEqual(self.state(), "VOID")
        self.assertTrue(any("No browser" in n["text"] for n in self.e.notes))

    def test_everything_stops_when_the_page_is_closed(self):
        self.serve(network=True)
        self.start_attempt()
        asyncio.run(self.page(0.3))
        self.assertTrue(wait_for(lambda: self.state() == "VOID", ALONE_S + 3))

    def test_on_this_computer_nothing_changes(self):
        self.serve(network=False)
        self.start_attempt()
        asyncio.run(self.page(0.3))
        time.sleep(ALONE_S + 1.0)
        self.assertIn(self.state(), ("COUNT", "RUN"))


if __name__ == "__main__":
    unittest.main()
