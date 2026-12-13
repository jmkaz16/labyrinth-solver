"""Tests of the Versus screen (a person against the machine), without camera or Arduino.

    python tests/test_versus.py
"""
import itertools
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "solver"))

from ui import versus as vs  # noqa: E402
from ui.engine import CommandError, Engine  # noqa: E402
from utils import load_config  # noqa: E402

CONFIG = load_config()
SIM = vs.load_sim()
TOUR = list(CONFIG["game"]["tour"])
DT = 1 / 30


def follow(attempt, points, t=0.0, seconds=0.02):
    """The camera sees the marble at each point."""
    for p in points:
        t += seconds
        attempt.step(t, p)
    return t


def line(a, b, n=40):
    return [tuple(p) for p in np.linspace(a, b, n)]


class TestSimRecords(unittest.TestCase):

    def test_every_challenge_has_a_time_and_a_track(self):
        keys = {vs.challenge_key(TOUR)} | {vs.challenge_key(p) for p in itertools.permutations("abcd", 2)}
        self.assertEqual(set(SIM["records"]), keys, "run tools/build_sim_records.py")
        for key, r in SIM["records"].items():
            self.assertAlmostEqual(sum(lg["s"] for lg in r["legs"]), r["total"], delta=0.1)
            self.assertAlmostEqual(r["track"][-1][0], r["total"], delta=0.1)
            self.assertEqual("-".join([r["legs"][0]["start"]] + [lg["goal"] for lg in r["legs"]]), key)


class TestRealRecords(unittest.TestCase):

    def test_best_complete_games_without_help(self):
        folder = Path(tempfile.mkdtemp())
        head = "t,state,leg,found,x,y,vx,vy,tx,ty,pitch,roll,event\n1,PLAYING,,1,1,1,0,0,,,0,0,\n"

        def game(name, total, why="at door"):
            legs = "".join(f"2,PLAYING,,,,,,,,,,,leg {a}->{b} ({'maze' if i % 2 == 0 else 'return'}) done in 5.0 s ({why})\n"
                           for i, (a, b) in enumerate(zip(TOUR[:-1], TOUR[1:])))
            (folder / name).write_text(f"{head}{legs}3,END_GAME,,,,,,,,,,,route done in {total} s\n", encoding="utf-8")
        game("run_20260101_100000_tour.csv", 80.5)
        game("run_20260101_110000_tour.csv", 70.5)
        game("run_20260101_120000_tour.csv", 10.5, why="by hand")
        game("demo_20260101_130000_tour.csv", 5.5)
        r = vs.real_records(folder, TOUR)
        self.assertEqual(r[vs.challenge_key(TOUR)]["total"], 70.5)
        self.assertEqual(r["a-d"]["total"], 5.0)
        self.assertNotIn("b-c", r)


class TestAttempt(unittest.TestCase):

    def attempt(self, labels, record=None):
        a = vs.Attempt(list(labels), "real", SIM, CONFIG, record)
        t = follow(a, [SIM["doors"][labels[0]]] * 3)
        self.assertEqual(a.start(t), "")
        t = follow(a, [SIM["doors"][labels[0]]] * 200, t)
        self.assertEqual(a.state, vs.RUN)
        return a, t

    def test_needs_the_marble_at_the_first_door(self):
        a = vs.Attempt(["a", "d"], "real", SIM, CONFIG, None)
        a.step(0.1, None)
        self.assertIn("door a", a.start(0.1))
        a.step(0.2, SIM["doors"]["d"])
        self.assertIn("door a", a.start(0.2))

    def test_moving_the_marble_during_the_countdown(self):
        a = vs.Attempt(["a", "d"], "real", SIM, CONFIG, None)
        a.step(0.1, SIM["doors"]["a"])
        a.start(0.1)
        t = follow(a, [SIM["doors"]["d"]] * 60, 0.1)
        self.assertEqual(a.state, vs.WAIT)
        self.assertIn("left", a.view(t)["why"])

    def test_missed_frames_do_not_cancel_the_countdown(self):
        """The real camera misses some frames: the attempt has to start, and the arrows to work."""
        a = vs.Attempt(["a", "d"], "real", SIM, CONFIG, None)
        door = SIM["doors"]["a"]
        a.step(0.1, door)
        a.step(0.13, None)                                # also when Start is pressed
        self.assertEqual(a.start(0.13), "")
        t = follow(a, ([door] * 10 + [None] * 5 + [door, None]) * 12, 0.13)
        self.assertEqual(a.state, vs.RUN)
        a.set_keys(1, 0, 1, t)
        follow(a, [None, door] * 5, t)
        self.assertGreater(a.command[1], 0)

    def test_marble_gone_during_the_countdown(self):
        a = vs.Attempt(["a", "d"], "real", SIM, CONFIG, None)
        a.step(0.1, SIM["doors"]["a"])
        a.start(0.1)
        t = follow(a, [None] * 60, 0.1)
        self.assertEqual(a.state, vs.WAIT)
        self.assertIn("camera", a.view(t)["why"])

    def test_the_track_of_the_machine_wins_every_challenge(self):
        for key, r in SIM["records"].items():
            with self.subTest(key=key):
                a, t = self.attempt(key.split("-"), dict(r, total=1e6))
                follow(a, [p[1:] for p in r["track"]] + [r["track"][-1][1:]] * 10, t, 0.1)
                self.assertEqual(a.state, vs.DONE)
                self.assertTrue(a.view(t)["win"])

    def test_around_the_maze_does_not_count(self):
        x0, y0, x1, y1 = SIM["maze_box"]
        a, t = self.attempt("ab")
        (ax, ay), (bx, by) = SIM["doors"]["a"], SIM["doors"]["b"]
        out = y0 - 22
        t = follow(a, line((ax, ay), (ax, out)) + line((ax, out), (bx, out)) + [(bx, by)] * 40, t)
        self.assertEqual((a.state, a.leg_i), (vs.RUN, 0))

    def test_marble_out_of_sight(self):
        a, t = self.attempt("ad")
        t = follow(a, [None] * 50, t)                     # 1 s: only a warning
        self.assertTrue(a.view(t)["lost"])
        self.assertEqual(a.state, vs.RUN)
        t = follow(a, [None] * 60, t)
        self.assertEqual(a.state, vs.VOID)
        self.assertEqual(a.command, (0.0, 0.0))

    def test_keys_tilt_little_by_little_up_to_the_limit(self):
        a, t = self.attempt("ad")
        a.set_keys(1, 0, 1, t)
        a.step(t + 0.1, (300, 300))
        self.assertTrue(0 < a.command[1] < 1.5)
        for k in range(20):
            a.set_keys(1, 0, 2 + k, t + 0.1 * k)
            a.step(t + 0.1 * (k + 1), (300, 300))
        self.assertAlmostEqual(a.command[1], a.limit)
        a.set_keys(0, -1, 1.5, t + 2)                     # late request: ignored
        self.assertEqual(a.keys, (1, 0))
        for k in range(12):                               # the page does not answer any more
            a.step(t + 2.1 + 0.1 * k, (300, 300))
        self.assertEqual(a.command[1], 0)

    def test_directions(self):
        """Right arrow: right side down (roll +). Down arrow: door d down (pitch -, SerialBridge)."""
        a, t = self.attempt("ad")
        a.set_stick(dict(link=True, buttons=[], left=[127, 127]))
        a.step(t + 0.05, (300, 300))
        pitch, roll = a.command
        self.assertTrue(roll > 0 > pitch)
        self.assertLessEqual(max(abs(pitch), abs(roll)), a.limit + 1e-9)
        a.set_stick(dict(link=True, buttons=["start"], left=[8, -8]))
        a.step(t + 0.1, (300, 300))
        self.assertEqual(tuple(abs(v) for v in a.command), (0, 0))
        self.assertTrue(a.set_stick(dict(link=True, buttons=["start"], left=[0, 0])))


class TestVersusEngine(unittest.TestCase):

    def setUp(self):
        folder = Path(tempfile.mkdtemp())
        self.folder = folder
        self.e = Engine(log_dir=folder, overrides_path=folder / "ui.json")
        self.e.start()
        self.addCleanup(self.e.close)
        self.wait_for(lambda f, s: s["link"]["ready"])
        self.e.call("screen", {"name": "versus"})

    def wait_for(self, done, limit=12.0):
        t = time.monotonic()
        while time.monotonic() - t < limit:
            _, f, s, _ = self.e.wait(-1)
            try:
                if f and s and done(f, s):
                    return f, s
            except TypeError:                             # the attempt is not published yet
                pass
            time.sleep(0.01)
        raise AssertionError(f"timeout: {f.get('versus')}")

    def test_simulation_without_camera(self):
        sent = []
        write = self.e.link.device.write
        self.e.link.device.write = lambda data: (sent.append(data), write(data))[1]
        self.e.call("versus", {"where": "sim", "labels": ["a", "d"]})
        self.wait_for(lambda f, s: f["versus"] and f["versus"]["at_start"])
        self.e.call("versus_start", {})
        self.assertRaises(CommandError, self.e.call, "option", {"key": "control.max_tilt_deg", "value": 3})
        self.wait_for(lambda f, s: f["versus"]["state"] == "RUN")
        start = self.wait_for(lambda f, s: f["versus"]["ball"])[0]["versus"]["ball"]
        t = time.monotonic()
        while time.monotonic() - t < 1.5:
            self.e.call("versus_input", {"x": 0, "y": 1, "n": time.monotonic()})
            time.sleep(0.05)
        f, _ = self.wait_for(lambda f, s: f["versus"]["ball"][1] > start[1] + 5)
        self.assertNotEqual(f["versus"]["servos"], [90.0] * 6)
        self.assertIsNotNone(f["versus"]["ghost"])
        self.assertEqual(sent, [], "the real platform must not move")
        self.e.call("stop", {})
        self.wait_for(lambda f, s: f["versus"]["state"] == "VOID")
        self.assertEqual(list(self.folder.glob("*.csv")), [])           # nothing is saved

    def test_what_is_missing_is_explained(self):
        self.assertRaises(CommandError, self.e.call, "versus", {"where": "real", "labels": ["a", "d"]})
        self.assertRaises(CommandError, self.e.call, "versus", {"where": "sim", "labels": ["a", "a"]})
        self.assertRaises(CommandError, self.e.call, "versus_pad", {"on": True})
        self.assertRaises(CommandError, self.e.call, "new_game", {"mode": "tour"})

    def test_real_board_with_the_demo_camera_and_gamepad(self):
        self.e.call("camera", {"id": "demo"})
        self.wait_for(lambda f, s: s["board_seen"])
        self.e.call("accept_board", {"skip": True})
        self.wait_for(lambda f, s: s["oriented"])
        self.e.call("map", {})
        self.wait_for(lambda f, s: s["map"]["version"] > 0)
        self.e.call("versus", {"where": "real", "labels": ["a", "d"]})
        self.wait_for(lambda f, s: f["versus"]["at_start"])
        self.e.call("versus_start", {})
        self.e.call("versus_leave", {})
        self.e.call("versus_pad", {"on": True})
        self.wait_for(lambda f, s: f["pad"] and f["pad"]["link"])
        self.e.call("versus", {"where": "real", "labels": ["a", "d"]})
        self.wait_for(lambda f, s: f["versus"]["at_start"])
        self.e.call("versus_start", {})
        self.wait_for(lambda f, s: f["versus"]["state"] == "RUN")
        self.wait_for(lambda f, s: f["servos"] and f["servos"] != [90.0] * 6)       # the stick moves it
        self.assertFalse(self.e.link.pad_on)
        self.assertTrue(self.e.link.listening)                   # the frames do not switch it off
        self.e.call("screen", {"name": "play"})
        self.wait_for(lambda f, s: f["pad"] is None and f["versus"] is None and f["servos"] == [90.0] * 6)
        self.wait_for(lambda f, s: not self.e.link.listening)

    def test_arrows_move_a_real_port_when_the_camera_misses_frames(self):
        from ui import engine as eng, link
        from ui.demo import DemoCamera, demo_config
        sent, frames, track = [], itertools.count(), eng.bt.track_ball

        class Esp32(link.DemoPort):
            def write(self, data):
                sent.append(data)
                return super().write(data)

        def misses(*args):
            found = track(*args)
            return (False, (0.0, 0.0), (0.0, 0.0)) if next(frames) % 7 == 0 else found
        cam = DemoCamera(demo_config(self.e.cfg), self.e._demo_tilt)
        with mock.patch.object(eng, "open_camera", lambda *_: cam), mock.patch.object(eng.bt, "track_ball", misses), \
                mock.patch.object(link.serial, "Serial", lambda *_, **__: Esp32()):
            self.e.call("port", {"port": "COM6"})
            self.e.call("camera", {"id": 0})
            self.wait_for(lambda f, s: s["link"]["ready"] and s["board_seen"])
            cam.world.pos = None
            self.e.call("accept_board", {"skip": True})
            self.wait_for(lambda f, s: s["oriented"])
            self.e.call("map", {})
            self.wait_for(lambda f, s: s["map"]["version"] > 0)
            self.e.call("versus", {"where": "real", "labels": ["a", "d"]})
            cam.world.place(*self.e.maps["doors"]["a"])
            self.wait_for(lambda f, s: f["versus"]["at_start"])
            self.e.call("versus_start", {})
            self.wait_for(lambda f, s: f["versus"]["state"] == "RUN")
            for _ in range(20):
                self.e.call("versus_input", {"x": 1, "y": 0, "n": time.monotonic()})
                time.sleep(0.05)
            self.assertTrue([d for d in sent if d.startswith(b"<0,") and int(d[3:-2]) > 20], sent[-5:])
            self.e.call("stop", {})


if __name__ == "__main__":
    unittest.main()
