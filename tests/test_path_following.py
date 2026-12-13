"""Path following: speed along the path (planning.astar.path_reference), delay-compensated state
(control.estimator), LQR (control.lqr) and the two control laws of control.pid that use them.

    python -m unittest tests.test_path_following -v

No camera, Arduino or serial port needed.
"""
import copy
import math
import sys
import unittest
from collections import deque
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "solver"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main as game_main  # noqa: E402
from control import estimator, lqr, pid  # noqa: E402
from planning import astar  # noqa: E402
from utils import load_config  # noqa: E402

DT = 1 / 30
G = 330.0                   # px/s2 per deg, as measured on the platform


def config(mode="velocity"):
    cfg = copy.deepcopy(load_config())
    cfg["control"].update(mode=mode, max_tilt_deg=5.0)
    return cfg


def line(a, b, step=5):
    n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / step))
    return [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)]


def simulate(path, cfg, seconds, slope=(0.0, 0.0), delay=0.17, stiction=1.0, start=None):
    """Marble on a plane with the measured model. Returns the positions, one per frame."""
    path = list(path)           # a new path object restarts the follower, as in every leg
    pid.reset_pid()
    pid.reset_output()
    pos, vel = np.array(start or path[0], dtype=float), np.zeros(2)
    sent = deque([(0.0, np.zeros(2))])
    out, h = [pos.copy()], 0.005
    for k in range(int(seconds / DT)):
        t = k * DT
        ref, _ = astar.path_reference(path, tuple(pos), cfg)
        pitch, roll = pid.compute_tilt(tuple(pos), tuple(vel), ref["target"], DT, cfg, ref)
        sent.append((t, np.array([roll, -pitch])))
        for i in range(round(DT / h)):
            now = t + i * h
            while len(sent) > 1 and sent[1][0] <= now - delay:
                sent.popleft()
            tilt = sent[0][1] + np.array(slope)
            if np.hypot(*vel) < 4 and np.hypot(*tilt) < stiction:
                vel[:] = 0
                continue
            vel += G * tilt * h
            speed = np.hypot(*vel)
            vel *= max(0.0, 1 - 30 * h / max(speed, 1e-6))
            pos += vel * h
        out.append(pos.copy())
    return np.array(out)


class TestPathReference(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.cruise = self.cfg["planning"]["cruise_speed_px_s"]
        self.corner = self.cfg["planning"]["corner_speed_px_s"]

    def walk(self, path, pos):
        """Reference at `pos` after rolling there along the path (the follower never jumps)."""
        for q in path:
            ref, _ = astar.path_reference(path, q, self.cfg)
            if math.hypot(q[0] - pos[0], q[1] - pos[1]) < 4:
                break
        return astar.path_reference(path, pos, self.cfg)[0]

    def speed(self, path, pos):
        return self.walk(path, pos)["speed"]

    def test_waypoints_are_not_stops(self):
        path = line((50, 100), (550, 100))
        for x in range(60, 400, 7):
            self.assertAlmostEqual(self.speed(path, (x, 100)), self.cruise)

    def test_slower_in_a_corner_and_fast_again_after_it(self):
        path = line((50, 100), (350, 100)) + line((350, 100), (350, 500))[1:]
        self.assertAlmostEqual(self.speed(path, (100, 100)), self.cruise)
        self.assertLess(self.speed(path, (350, 100)), self.corner + 5)
        self.assertAlmostEqual(self.speed(path, (350, 200)), self.cruise)

    def test_brakes_before_the_goal(self):
        path = line((50, 100), (550, 100))
        self.assertLess(self.speed(path, (545, 100)), self.cruise)

    def test_direction(self):
        path = line((50, 100), (550, 100))
        self.walk(path, (200, 100))
        ref, _ = astar.path_reference(path, (200, 110), self.cfg)
        np.testing.assert_allclose(ref["direction"], (1, 0), atol=1e-6)
        np.testing.assert_allclose(ref["point"], (200, 100), atol=1e-6)


class TestClearance(unittest.TestCase):
    def test_path_goes_along_the_middle(self):
        grid = np.ones((40, 60), np.uint8)
        grid[10:21, :] = 0                                  # corridor, middle row 15
        path = astar.plan_path(grid, (12, 12 * 5), (280, 12 * 5), clearance_px=35.0)
        y = [p[1] for p in path[10:-10]]
        self.assertTrue(all(abs(v - 77) <= 5 for v in y), y)


class TestEstimator(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.delay = self.cfg["control"]["estimator"]["delay_s"]
        estimator.reset()

    def test_predicts_the_delay_and_the_slope(self):
        """Constant tilt on a sloping board, seen delay_s late."""
        tilt, slope = 0.8, -0.3
        a = G * (tilt + slope)
        for k in range(60):
            t = max(0.0, k * DT - self.delay)
            pos, vel, slope_est = estimator.update((100 + a * t * t / 2, 50), (a * t, 0), DT, self.cfg)
            estimator.record(0.0, tilt)
        self.assertAlmostEqual(vel[0], a * 59 * DT, delta=12)
        self.assertAlmostEqual(slope_est[0], slope, delta=0.08)

    def test_stopped_marble_is_not_predicted_to_move(self):
        for _ in range(60):
            pos, vel, _ = estimator.update((100, 50), (0, 0), DT, self.cfg)
            estimator.record(0.0, 1.0)
        self.assertEqual(vel, (0.0, 0.0))
        self.assertAlmostEqual(pos[0], 100, delta=3)


class TestLqr(unittest.TestCase):
    def test_gain_is_stable_and_penalties_work(self):
        k = lqr.gain(G, DT, 110.0, 180.0, 0.8)
        A = np.array([[1, DT], [0, 1]])
        B = np.array([[G * DT * DT / 2], [G * DT]])
        self.assertLess(max(abs(np.linalg.eigvals(A - B @ np.array([k])))), 1.0)
        stronger = lqr.gain(G, DT, 110.0, 180.0, 1.6)        # tilt is cheaper
        self.assertGreater(stronger[0], k[0])
        self.assertGreater(stronger[1], k[1])


class TestClosedLoop(unittest.TestCase):
    PATH = line((60, 600), (60, 100)) + line((60, 100), (400, 100))[1:]

    def test_both_laws_run_the_path_without_stopping(self):
        for mode in ("velocity", "lqr"):
            for slope in ((0, 0), (0.5, 0.4)):
                with self.subTest(mode=mode, slope=slope):
                    p = simulate(self.PATH, config(mode), 14, slope)
                    self.assertLess(np.hypot(*(p - [400, 100]).T).min(), 25, "goal not reached")
                    i = int(np.argmax(np.hypot(*(p - [400, 100]).T) < 25))      # arrival
                    v = np.hypot(*np.diff(p[:i], axis=0).T) / DT
                    self.assertLess(v.max(), 250, "too fast")
                    rolling = v[int(np.argmax(v > 40)):]
                    self.assertLess((rolling < 10).mean(), 0.1, "stops on the way")

    def test_push_grows_while_stuck(self):
        """Static friction of 2.5 deg: the normal control (about 0.7 deg) never moves the marble."""
        for mode in ("velocity", "lqr"):
            with self.subTest(mode=mode):
                p = simulate(line((60, 100), (500, 100)), config(mode), 8, stiction=2.5)
                self.assertGreater(p[-1][0], 200)


class TestWrongSideOfTheWall(unittest.TestCase):
    """Board with a wall at x = 300 and a door at y = 300."""

    def setUp(self):
        maze, back = np.ones((132, 128), np.uint8), np.ones((132, 128), np.uint8)
        maze[10:120, 60:120] = 0
        back[10:120, 10:60] = 0
        self.maps = {"grid": {game_main.MAZE: maze, game_main.BACK: back},
                     "doors": {"a": (300, 300), "b": (300, 100), "d": (590, 590)},
                     "maze_box": (300.0, 50.0, 600.0, 600.0)}
        self.cfg = config()

    def test_maze_leg_enters_by_its_door(self):
        leg = game_main.Leg(0, game_main.MAZE, "a", "d", (300, 300), (590, 590))
        path = game_main.plan_from_marble((100, 550), leg, self.maps, self.cfg)
        self.assertLess(min(math.hypot(x - 300, y - 300) for x, y in path), 8)
        self.assertLess(math.hypot(path[0][0] - 100, path[0][1] - 550), 8)

    def test_return_leg_leaves_by_the_nearest_door(self):
        leg = game_main.Leg(1, game_main.BACK, "a", "x", (300, 300), (100, 100))
        path = game_main.plan_from_marble((350, 110), leg, self.maps, self.cfg)
        self.assertLess(min(math.hypot(x - 300, y - 100) for x, y in path), 8)
        self.assertGreater(min(math.hypot(x - 300, y - 300) for x, y in path), 100)


if __name__ == "__main__":
    unittest.main()
