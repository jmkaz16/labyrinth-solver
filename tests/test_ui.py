"""Tests of the graphical interface (solver/ui), without camera or Arduino.

    python tests/test_ui.py
"""
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "solver"))

from ui import firmware_model as fm, history, options  # noqa: E402
from ui.engine import CommandError, Engine  # noqa: E402
from ui.link import PlatformLink, command_for  # noqa: E402
from utils import load_config  # noqa: E402


class TestFirmwareModel(unittest.TestCase):
    """The 3D view is only right if it mixes the servos like firmware/src/stewart.cpp."""

    def test_flat_and_limits(self):
        self.assertEqual(fm.tilt_pose(0, 0), (90,) * 6)
        for pose in (fm.tilt_pose(90, 90), fm.shift_pose(-90, 90), fm.tilt_pose(500, -500)):
            self.assertTrue(all(90 - fm.MAX_TILT <= a <= 90 + fm.MAX_TILT for a in pose))

    def test_tilt_mixing(self):
        lo, hi = 90 - fm.MAX_TILT, 90 + fm.MAX_TILT
        self.assertEqual(fm.tilt_pose(90, 0), (hi, hi, lo, hi, lo, lo))
        self.assertEqual(fm.tilt_pose(0, 90), (hi, lo, hi, hi, lo, hi))

    def test_commands(self):
        m = fm.ServoModel()
        self.assertIsNone(m.angles)
        self.assertTrue(m.apply("<-45,0>", 0.0))
        self.assertEqual(m.units, (-45, 0))
        self.assertTrue(m.apply("J3,120", 0.0))
        self.assertEqual(m.angles[2], 120)
        self.assertFalse(m.apply("J7,90", 0.0))
        self.assertFalse(m.apply("hello", 0.0))
        self.assertTrue(m.apply("X", 0.0))
        self.assertIsNone(m.angles)

    def test_sequence_goes_through_its_poses(self):
        m = fm.ServoModel()
        m.apply("S", 10.0)
        self.assertEqual(m.at(10.0), tuple(float(a) for a in fm.POSES["F"]))
        self.assertEqual(m.at(99.0), tuple(float(a) for a in fm.POSES["R"]))

    def test_poses_are_the_ones_of_the_firmware(self):
        """Reads the angles of every fixed pose from stewart.cpp."""
        source = (REPO / "firmware" / "src" / "stewart.cpp").read_text(encoding="utf-8", errors="replace")
        names = dict(H="HomePosition", U="UpPosition", D="DownPosition", L="TurnLeft", R="TurnRight",
                     B="MoveBack", F="MoveFront", b="TiltBack", f="TiltForward", l="TiltLeft", r="TiltRight",
                     a="RotateLeft", d="RotateRight")
        names.update({str(n): f"Quadrant{n}" for n in range(1, 5)})
        self.assertEqual(set(names), set(fm.POSES))
        for letter, name in names.items():
            body = source.split(f"void Stewart::{name}()")[1].split("\n}")[0]
            found = dict(re.findall(r"Servo(\d)\.write\((\d+)\)", body))
            self.assertEqual(tuple(int(found[str(n)]) for n in range(1, 7)), fm.POSES[letter], name)


    def test_gamepad_mixing(self):
        """Stewart::poseSmooth: each axis alone is the pose of its own command, together they never saturate."""
        self.assertEqual(fm.gamepad_pose(45, -30), fm.tilt_pose(45, -30))
        self.assertEqual(fm.gamepad_pose(0, 0, -20, 50), fm.shift_pose(-20, 50))
        source = (REPO / "firmware" / "src" / "stewart.cpp").read_text(encoding="utf-8")
        table = re.search(r"long d\[6\] = \{(.*?)\};", source, re.S)[1].replace("(long)", "")
        for axes in ((60, 0, 0, 0, 0, 0), (0, 60, 0, 0, 0, 0), (0, 0, 60, 0, 0, 0), (0, 0, 0, 60, 0, 0),
                     (0, 0, 0, 0, 60, 0), (0, 0, 0, 0, 0, 60), (10, -20, 15, 5, -12, 8)):
            dP, dR, mP, mR, t, h = (v * fm.MAX_TILT / 90 for v in axes)
            d = eval(f"[{table}]", {}, dict(dP=dP, dR=dR, mP=-mP, mR=mR, t=t, h=h))
            for a, b in zip(fm.gamepad_pose(*axes), d):
                self.assertAlmostEqual(a, 90 + b)
        full = fm.gamepad_pose(90, 90, 90, 90, 90, 90)
        self.assertTrue(all(abs(a - 90) <= fm.MAX_TILT + 0.01 for a in full))

    def test_gamepad_report(self):
        header = (REPO / "firmware" / "include" / "gamepad.h").read_text(encoding="utf-8")
        names = re.findall(r"PAD_(\w+)", header.split("enum GamepadButton")[1].split("}")[0])
        self.assertEqual(tuple(n.lower() for n in names), fm.PAD_BUTTONS)
        r = fm.parse_gamepad("@1,2,33,-5,0,0,7,0,255,-3,4,90,90,90,90,90,91")
        self.assertEqual((r["link"], r["level"], r["buttons"], r["r2"], r["units"]), (True, 2, ["cross", "r1"], 255, (-3, 4)))
        self.assertEqual(r["servos"][5], 91)
        self.assertIsNone(fm.parse_gamepad("@1,2,0,0,0,0,0,0,0,0,0,-1,-1,-1,-1,-1,-1")["servos"])
        for wrong in ("@", "@1,2", "@1,2,x,0,0,0,0,0,0,0,0,90,90,90,90,90,90", "K"):
            self.assertIsNone(fm.parse_gamepad(wrong))


class TestLink(unittest.TestCase):

    def setUp(self):
        self.link = PlatformLink(load_config(), None, demo=True)
        self.addCleanup(self.link.close)
        self.run_until(lambda: self.link.ready)

    def run_until(self, done, limit=4.0):
        t = time.monotonic()
        while not done() and time.monotonic() - t < limit:
            self.link.poll()
            time.sleep(0.002)
        self.assertTrue(done())

    def test_commands_are_clamped(self):
        self.assertEqual(command_for("tilt", [200, -3.4]), "I90,-3")
        self.assertEqual(command_for("servo", [9, -5]), "J6,0")
        self.assertRaises(ValueError, command_for, "raw", ["a\nb"])
        self.assertRaises(ValueError, command_for, "other", [1, 2])

    def test_only_the_last_slider_value_is_sent(self):
        for v in range(0, 50, 10):
            self.link.submit("tilt", [v, 0])
        self.run_until(lambda: self.link.idle)
        self.assertEqual([x for x in self.link.lines if x.startswith(">")], ["> I40,0"])

    def test_level_forgets_the_waiting_commands(self):
        self.link.submit("raw", ["U"])
        self.run_until(lambda: self.link.idle)
        self.link.submit("raw", ["D"])
        self.link.submit("raw", ["F"])
        self.link.level()
        self.run_until(lambda: self.link.idle)
        self.assertEqual(self.link.servos(), (90.0,) * 6)
        self.assertNotIn("> F", self.link.lines)

    def test_released_servos_are_not_powered_by_level(self):
        self.link.level()
        for _ in range(20):
            self.link.poll()
            time.sleep(0.002)
        self.assertIsNone(self.link.servos())

    def test_gamepad_takes_and_gives_back_the_control(self):
        self.link.gamepad(True)
        self.run_until(lambda: self.link.pad and self.link.pad["link"])
        self.assertTrue(self.link.pad_on)
        self.assertFalse(any(line.startswith("@") for line in self.link.lines))
        self.run_until(lambda: self.link.units != (0, 0))     # the 3D view follows the gamepad
        self.link.level()                                     # STOP
        self.run_until(lambda: not self.link.pad_on and self.link.idle)
        self.assertIsNone(self.link.pad)
        self.assertEqual(self.link.servos(), (90.0,) * 6)
        self.assertEqual([x for x in self.link.lines if x[0] == ">"], ["> G1", "> G0"])

    def test_a_board_without_gamepad(self):
        self.link.gamepad(True)
        self.run_until(lambda: self.link.pad_starting and not self.link._jobs)
        self.link.bridge.poll_rx = lambda: ["E,the gamepad needs an ESP32"]
        self.link.poll()
        self.assertFalse(self.link.pad_on or self.link.pad_starting)
        self.assertEqual(self.link.pad_error, "the gamepad needs an ESP32")

    def test_reply_time_is_measured(self):
        self.link.submit("raw", ["?"])
        self.run_until(lambda: self.link.replies == 1)
        self.assertTrue(5 < self.link.port.rtt_ms[-1] < 80)


class TestOptions(unittest.TestCase):

    def test_settings_yaml_is_not_changed(self):
        base = load_config()
        new = options.apply(base, {"control.max_tilt_deg": 3.0})
        self.assertEqual(new["control"]["max_tilt_deg"], 3.0)
        self.assertEqual(base, load_config())

    def test_wrong_values(self):
        self.assertRaises(ValueError, options.check, "control.max_tilt_deg", 50)
        self.assertRaises(ValueError, options.check, "control.mode", "magic")
        self.assertRaises(ValueError, options.check, "serial.port", "COM1")

    def test_defaults_are_inside_the_ranges(self):
        base = load_config()
        for o in options.OPTIONS:
            options.check(o["key"], options.get(base, o["key"]))

    def test_save_and_restore(self):
        path = Path(tempfile.mkdtemp()) / "ui.json"
        options.save_overrides({"control.max_tilt_deg": 4.0}, path)
        self.assertEqual(options.load_overrides(path), {"control.max_tilt_deg": 4.0})
        options.save_overrides({}, path)
        self.assertFalse(path.exists())
        path.write_text('{"control.max_tilt_deg": 99, "x.y": 1}', encoding="utf-8")
        self.assertEqual(options.load_overrides(path), {})


class TestHistory(unittest.TestCase):
    HEAD = "t,state,leg,found,x,y,vx,vy,tx,ty,pitch,roll,event\n"

    def test_read_and_best_times(self):
        folder = Path(tempfile.mkdtemp())
        body = ("1.0,PLAYING,a->d (maze),1,100,200,30,40,,,1.0,-1.0,\n"
                "2.0,PLAYING,a->d (maze),0,0,0,0,0,,,0,0,\n"
                "3.0,PLAYING,,,,,,,,,,,leg a->d (maze) done in {} s (at door d)\n"
                "3.0,END_GAME,,,,,,,,,,,PLAYING -> END_GAME: route done in {} s\n")
        for name, s in (("run_20261213_100000_tour.csv", 12.5), ("run_20261213_110000_tour.csv", 9.5),
                        ("demo_20261213_120000_tour.csv", 1.0)):
            (folder / name).write_text(self.HEAD + body.format(s, s), encoding="utf-8")
        (folder / "other.csv").write_text("x", encoding="utf-8")
        out = history.list_runs(folder)
        self.assertEqual(out["count"], 3)
        self.assertTrue(out["runs"][0]["demo"])                    # newest first
        self.assertEqual(out["best"]["a→d maze"]["s"], 9.5)        # the demo does not count
        run = history.read_run(folder / "run_20261213_100000_tour.csv")
        self.assertEqual((run["total_s"], run["seen"], run["track"][0][5]), (12.5, 50.0, 50.0))


class TestEngine(unittest.TestCase):
    """The buttons of the page, with the simulated camera and Arduino."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        cls.e = Engine(log_dir=cls.folder, overrides_path=cls.folder / "ui.json")
        cls.e.start()
        cls.e.call("camera", {"id": "demo"})
        cls.wait_for(lambda f, s: s["board_seen"])
        cls.e.call("accept_board", {"skip": True})
        cls.wait_for(lambda f, s: s["oriented"])
        cls.e.call("map", {})
        cls.wait_for(lambda f, s: s["map"]["version"] > 0)

    @classmethod
    def tearDownClass(cls):
        cls.e.close()

    @classmethod
    def wait_for(cls, done, limit=12.0):
        t = time.monotonic()
        while time.monotonic() - t < limit:
            _, f, s, _ = cls.e.wait(-1)
            if f and s and done(f, s):
                return f, s
            time.sleep(0.02)
        raise AssertionError(f"timeout in state {f.get('state')}: {[n['text'] for n in s['notes']]}")

    def setUp(self):
        self.e.call("leave_game", {})
        self.e.call("screen", {"name": "play"})

    def start_select(self):
        self.e.call("new_game", {"mode": "select"})
        self.e.call("pick", {"door": "a"})
        self.e.call("pick", {"door": "d"})
        self.wait_for(lambda f, s: f["state"] == "WAIT_START" and f["ball"])
        self.e.call("key", {"key": "start"})

    def test_select_game_by_clicking(self):
        self.start_select()
        f, _ = self.wait_for(lambda f, s: f["state"] in ("PLAYING", "RETURN") and f["speed"] > 30)
        self.assertIsNotNone(f["target"])

    def test_the_route_arrives_with_its_state(self):
        self.e.call("new_game", {"mode": "select"})
        self.e.call("pick", {"door": "b"})
        self.e.call("pick", {"door": "d"})
        _, s = self.wait_for(lambda f, s: f["state"] == "WAIT_START")
        self.assertEqual(s["game"]["legs"][-1]["goal"], "d")

    def test_the_same_door_twice_is_taken_back(self):
        self.e.call("new_game", {"mode": "select"})
        self.e.call("pick", {"door": "a"})
        self.e.call("pick", {"door": "a"})
        self.wait_for(lambda f, s: f["select"] and f["select"]["chosen"] == [])

    def test_manual_control_and_game_never_together(self):
        self.assertRaises(CommandError, self.e.call, "move", {"kind": "raw", "args": ["U"]})
        self.start_select()
        self.assertRaises(CommandError, self.e.call, "screen", {"name": "platform"})
        self.e.call("leave_game", {})
        self.e.call("screen", {"name": "platform"})
        self.assertRaises(CommandError, self.e.call, "new_game", {"mode": "tour"})
        self.assertRaises(CommandError, self.e.call, "move", {"kind": "raw", "args": ["<9,9>"]})
        self.e.call("move", {"kind": "raw", "args": ["U"]})
        self.wait_for(lambda f, s: f["servos"] and f["servos"][0] == 180)
        self.e.call("screen", {"name": "play"})                    # leaving levels the platform
        self.wait_for(lambda f, s: f["servos"] == [90.0] * 6)

    def test_stop_ends_the_game_and_levels(self):
        self.start_select()
        self.wait_for(lambda f, s: f["servos"] and f["servos"] != [90.0] * 6)
        self.e.call("stop", {})
        self.wait_for(lambda f, s: f["state"] == "END_GAME" and f["servos"] == [90.0] * 6)

    def test_map_is_refused_with_the_marble_on_the_board(self):
        before = self.e.maps
        self.e.call("demo_marble", {"x": 350, "y": 52})
        self.wait_for(lambda f, s: f["ball"])
        board = [self.e.camera.cap.board()]
        self.assertRaises(CommandError, self.e._build_map, board[0])
        self.assertIs(self.e.maps, before)

    def test_a_simulated_marble_cannot_use_a_real_port(self):
        self.assertRaises(CommandError, self.e.call, "port", {"port": "COM99"})

    def test_settings_reach_the_next_game(self):
        self.e.call("option", {"key": "control.max_tilt_deg", "value": 3})
        self.assertEqual(self.e.cfg["control"]["max_tilt_deg"], 3)
        self.e.call("reset_options", {})
        self.assertEqual(self.e.cfg["control"]["max_tilt_deg"], self.e.defaults["control"]["max_tilt_deg"])

    def test_web_server(self):
        try:
            from fastapi.testclient import TestClient
        except (ImportError, RuntimeError):
            self.skipTest("httpx not installed")
        from ui.server import create_app
        http = TestClient(create_app(self.e))                      # without "with": the engine stays on
        self.assertIn("Labyrinth", http.get("/").text)
        self.assertEqual(http.get("/models/platform.glb").status_code, 200)
        self.assertEqual(http.get("/api/map.jpg").headers["content-type"], "image/jpeg")
        self.assertEqual(http.post("/api/check", json={}).status_code, 200)
        self.assertEqual(http.post("/api/camera_opened", json={}).status_code, 404)
        self.assertEqual(http.post("/api/key", json={"key": "start"}).status_code, 409)
        self.assertEqual(http.get("/api/runs/..%2Fsettings.yaml").status_code, 404)
        bad = {"origin": "http://example.com"}
        self.assertEqual(http.post("/api/stop", json={}, headers=bad).status_code, 403)
        self.assertEqual(http.get("/api/ping", headers={"host": "example.com"}).status_code, 403)
        with http.websocket_connect("/ws") as ws:
            data = ws.receive_bytes()
            self.assertGreater(len(data), 1000)


if __name__ == "__main__":
    unittest.main()
