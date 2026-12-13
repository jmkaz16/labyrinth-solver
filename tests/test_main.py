"""Tests for solver/main.py (state machine, routes, game modes) without camera or Arduino.

From the repository root:
    python -m unittest tests.test_main -v

The board is the synthetic one of tests/test_homography.py with a white floor. The marble is
drawn where the test wants it (it does not follow the physics): the tests check the states,
the legs, the commands sent and the log, not the control.
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOLVER_DIR = REPO / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import main as game_main  # noqa: E402
from main import (BACK, END_GAME, KEY_ESC, KEY_SPACE, MAZE, PLAYING, RETURN,  # noqa: E402
                  SELECT, WAIT_START, DryRunBridge, Game, RouteError, RunLog, build_maps,
                  build_route)
from tests.test_homography import FLOOR, GREEN, make_canvas  # noqa: E402
from utils import load_config  # noqa: E402
from vision import ball_tracker as bt  # noqa: E402
from vision import homography as hg  # noqa: E402

WHITE_FLOOR = (235, 235, 235)
FPS = 30.0
_MAPS = {}


def test_config() -> dict:
    cfg = load_config()
    cfg["hsv_ranges"]["ball_green"] = {"h_min": 40, "s_min": 80, "v_min": 50,
                                       "h_max": 85, "s_max": 255, "v_max": 255}
    cfg.setdefault("tracker", {})["parallax_correction"] = False
    return cfg


def empty_board(cfg) -> np.ndarray:
    img = make_canvas(cfg)
    img[(img == GREEN).all(axis=2)] = FLOOR                  # no marble
    img[(img == FLOOR).all(axis=2)] = WHITE_FLOOR            # real floor is white
    return img


def with_ball(board: np.ndarray, p, cfg) -> np.ndarray:
    img = board.copy()
    cv2.circle(img, (int(round(p[0])), int(round(p[1]))), int(cfg["board"]["ball_radius_px"]), GREEN, -1)
    return img


class GameTestCase(unittest.TestCase):

    def setUp(self):
        hg.reset_homography()
        self.cfg = test_config()
        self.board = empty_board(self.cfg)
        if "maps" not in _MAPS:                               # building the grids takes a while
            _MAPS["maps"] = build_maps(self.board, self.cfg)
        self.maps = _MAPS["maps"]
        self.bridge = DryRunBridge()
        self.t = 0.0

    def new_game(self, mode="tour", log=None):
        return Game(self.cfg, mode, self.bridge, self.maps, log)

    def step(self, game, p=None, key=None, rx=None, frames=1):
        for _ in range(frames):
            canvas = self.board if p is None else with_ball(self.board, p, self.cfg)
            game.step(canvas, self.t, key, rx)
            key, rx = None, None
            self.t += 1.0 / FPS

    def start(self, game, labels):
        self.assertTrue(game.set_route(labels, self.t), game.message)
        door = self.maps["doors"][labels[0]]
        self.step(game, door, frames=3)
        self.step(game, door, key=KEY_SPACE)
        self.assertIn(game.state, (PLAYING, RETURN))

    def follow_leg(self, game, step_px=4.0, hold_s=0.8):
        """Moves the marble along the current leg path, then keeps it at the end."""
        leg = game.leg
        path = np.asarray(leg.path, dtype=float)
        seg = np.hypot(*np.diff(path, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        for d in np.arange(0, s[-1], step_px):
            p = [np.interp(d, s, path[:, 0]), np.interp(d, s, path[:, 1])]
            self.step(game, p)
            if game.leg is not leg:
                return
        for _ in range(int(hold_s * FPS)):
            if game.leg is not leg or game.state == END_GAME:
                return
            self.step(game, path[-1])


class TestRoutes(GameTestCase):

    def test_tour_legs_alternate_maze_and_return(self):
        legs = build_route(list(game_main.DEFAULTS["tour"]), self.maps)
        self.assertEqual([(lg.start, lg.goal) for lg in legs],
                         [("a", "d"), ("d", "b"), ("b", "d"), ("d", "c"), ("c", "d"), ("d", "a")])
        self.assertEqual([lg.kind for lg in legs], [MAZE, BACK] * 3)
        self.assertTrue(all(len(lg.path) > 10 for lg in legs))

    def test_select_route_is_maze_then_return(self):
        legs = build_route(["b", "d", "a"], self.maps)
        self.assertEqual([lg.kind for lg in legs], [MAZE, BACK])
        self.assertEqual(legs[0].start_px, self.maps["doors"]["b"])
        self.assertEqual(legs[1].goal_px, self.maps["doors"]["a"])

    def test_bad_routes_are_rejected(self):
        for labels in (["a"], ["a", "a"], ["a", "x"]):
            with self.subTest(labels=labels), self.assertRaises(RouteError):
                build_route(labels, self.maps)

    def test_leg_without_path_is_rejected(self):
        maps = {"doors": self.maps["doors"],
                "grid": {MAZE: np.ones_like(self.maps["grid"][MAZE]), BACK: self.maps["grid"][BACK]}}
        with self.assertRaises(RouteError):
            build_route(["a", "d"], maps)
        game = Game(self.cfg, "select", self.bridge, maps)
        self.assertFalse(game.set_route(["a", "d"]))
        self.assertEqual(game.state, SELECT)
        self.assertIn("rejected", game.message)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            self.new_game("random")


class TestStart(GameTestCase):

    def test_waits_for_the_marble_at_the_first_door(self):
        game = self.new_game()
        game.set_route(["a", "d"])
        self.step(game, key=KEY_SPACE)                          # no marble
        self.assertEqual(game.state, WAIT_START)
        self.step(game, (330, 330), frames=3)
        self.step(game, (330, 330), key=KEY_SPACE)              # marble far from door a
        self.assertEqual(game.state, WAIT_START)
        self.assertIn("move it", game.message)
        self.assertEqual(self.bridge.sent[-1], (0.0, 0.0))     # level while waiting
        a = self.maps["doors"]["a"]
        self.step(game, a, frames=15)                           # tracker drops the old track first
        self.assertIn("SPACE", game.message)
        self.step(game, a, key=KEY_SPACE)
        self.assertEqual(game.state, PLAYING)

    def test_arduino_button_starts(self):
        game = self.new_game()
        game.set_route(["a", "d"])
        a = self.maps["doors"]["a"]
        self.step(game, a, frames=3)
        self.step(game, a, rx=["BTN_START"])
        self.assertEqual(game.state, PLAYING)


class TestPlay(GameTestCase):

    def test_full_tour(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = RunLog(Path(tmp) / "run.csv", echo=False)
            game = self.new_game("tour", log)
            self.start(game, list(game_main.DEFAULTS["tour"]))
            states = []
            while game.state in (PLAYING, RETURN):
                states.append(game.state)
                self.follow_leg(game)
            log.close()
            self.assertEqual(game.state, END_GAME)
            self.assertTrue(all(lg.t_end is not None for lg in game.legs))
            kinds = [s for i, s in enumerate(states) if i == 0 or s != states[i - 1]]
            self.assertEqual(kinds, [PLAYING, RETURN] * 3)
            self.assertEqual(self.bridge.sent[-1], (0.0, 0.0))  # level at the end
            rows = list(csv.DictReader(open(Path(tmp) / "run.csv", encoding="utf-8")))
            self.assertGreater(len(rows), 100)
            self.assertTrue(any("route done" in r["event"] for r in rows))

    def play_to_the_end(self, game):
        while game.state in (PLAYING, RETURN):
            self.follow_leg(game)

    def test_select_needs_entrance_and_exit_only(self):
        game = self.new_game("select")
        self.assertFalse(game.set_route(["a", "d", "c"]))
        self.assertEqual(game.state, SELECT)
        self.assertTrue(game.set_route(["a", "d"]))
        self.assertEqual([lg.kind for lg in game.legs], [MAZE])

    def test_select_ends_at_the_exit_and_points_again(self):
        game = self.new_game("select")
        self.start(game, ["c", "d"])                             # marble at the entrance
        self.assertEqual(len(game.legs), 1)                      # no approach leg
        self.play_to_the_end(game)
        self.assertEqual(game.state, END_GAME)
        self.assertIn("1/1 legs", game.message)
        self.step(game, self.maps["doors"]["d"], key=ord("r"))
        self.assertEqual(game.state, SELECT)                     # select mode: point again

    def test_select_goes_from_the_old_exit_to_the_new_entrance(self):
        game = self.new_game("select")
        d = self.maps["doors"]["d"]
        game.set_route(["b", "d"])
        self.step(game, d, frames=3)                             # marble still at the old exit
        self.step(game, d, key=KEY_SPACE)
        self.assertEqual([(lg.start, lg.goal, lg.kind) for lg in game.legs],
                         [("here", "b", BACK), ("b", "d", MAZE)])
        self.assertEqual(game.state, RETURN)
        self.play_to_the_end(game)
        self.assertEqual(game.state, END_GAME)
        self.assertIn("2/2 legs", game.message)

    def test_select_rolled_in_through_a_door_still_uses_the_lane(self):
        doors = self.maps["doors"]
        x0, y0, x1, y1 = self.maps["maze_box"]
        for start, goal in (("b", "d"), ("d", "a"), ("a", "d"), ("c", "d")):
            with self.subTest(start=start, goal=goal):
                inside = build_route([start, goal], self.maps)[0].path      # into the maze
                p = next(q for q in inside if np.hypot(q[0] - doors[start][0], q[1] - doors[start][1]) > 43)
                leg = game_main.approach_leg(p, goal, self.maps, self.cfg)
                self.assertEqual(leg.kind, BACK)
                deep = [q for q in leg.path if x0 + 45 < q[0] < x1 - 45 and y0 + 60 < q[1] < y1 - 60]
                self.assertEqual(deep, [], "it crosses the maze")

    def test_select_new_game_after_rolling_in_goes_round_the_lane(self):
        """Real game: it ended at b, the marble rolled 43 px in, and the new route began at d."""
        game = self.new_game("select")
        game.set_route(["d", "a"])
        b = self.maps["doors"]["b"]
        p = (b[0] + 7, b[1] + 43)
        self.step(game, p, frames=3)
        self.step(game, p, key=KEY_SPACE)
        self.assertEqual([(lg.goal, lg.kind) for lg in game.legs], [("d", BACK), ("a", MAZE)])
        self.assertEqual(game.state, RETURN)
        self.play_to_the_end(game)
        self.assertEqual(game.state, END_GAME)
        self.assertIn("2/2 legs", game.message)

    def test_select_from_inside_the_maze_goes_through_the_maze(self):
        game = self.new_game("select")
        game.set_route(["a", "d"])
        p = next(q for q in build_route(["b", "d"], self.maps)[0].path
                 if min(np.hypot(q[0] - x, q[1] - y) for x, y in self.maps["doors"].values()) > 120)
        self.step(game, p, frames=3)
        self.step(game, p, key=KEY_SPACE)
        self.assertEqual(game.legs[0].kind, MAZE)
        self.assertEqual(game.legs[0].goal, "a")
        self.assertEqual(game.state, PLAYING)

    def test_select_needs_to_see_the_marble(self):
        game = self.new_game("select")
        game.set_route(["a", "d"])
        self.step(game, None, key=KEY_SPACE)
        self.assertEqual(game.state, WAIT_START)
        self.assertIn("place the marble", game.message)

    def test_tour_play_again_goes_to_wait_start(self):
        game = self.new_game("tour")
        self.start(game, ["a", "d"])
        self.step(game, self.maps["doors"]["a"], key=KEY_ESC)
        self.assertEqual(game.state, END_GAME)
        self.step(game, key=ord("r"))
        self.assertEqual(game.state, WAIT_START)

    def test_tilt_points_towards_the_target(self):
        game = self.new_game()
        self.start(game, ["a", "d"])
        p = self.maps["doors"]["a"]
        self.step(game, p, frames=5)
        pitch, roll = self.bridge.sent[-1]
        tx, ty = game.target
        if abs(tx - p[0]) > 3:
            self.assertEqual(np.sign(roll), np.sign(tx - p[0]))      # +X -> roll > 0
        if abs(ty - p[1]) > 3:
            self.assertEqual(np.sign(pitch), -np.sign(ty - p[1]))    # +Y -> pitch < 0

    def test_replans_when_the_marble_leaves_the_path(self):
        game = self.new_game()
        self.start(game, ["a", "d"])
        far = game.leg.path[len(game.leg.path) // 2]                 # jump ahead along the maze
        self.step(game, (far[0], far[1]), frames=20)
        self.assertEqual(game.state, PLAYING)
        self.assertTrue(any("replanned" in e for _, e in game.log.events))
        d = np.hypot(game.leg.path[0][0] - far[0], game.leg.path[0][1] - far[1])
        self.assertLess(d, 30)                                       # new path starts at the marble

    def test_lost_marble_levels_and_continues(self):
        game = self.new_game()
        self.start(game, ["a", "d", "c"])
        self.step(game, None, frames=int(FPS * 3))
        self.assertEqual(game.state, PLAYING)                        # no pause state
        self.assertEqual(self.bridge.sent[-1], (0.0, 0.0))           # level while lost
        self.assertIn("lost", game.message)
        p = game.leg.path[5]
        self.step(game, p, frames=15)
        self.assertEqual(game.state, PLAYING)
        self.assertNotEqual(self.bridge.sent[-1], (0.0, 0.0))        # controlling again

    def test_maze_leg_ends_when_the_marble_is_in_the_return_lane(self):
        game = self.new_game()
        self.start(game, ["a", "d", "c"])
        dx, dy = self.maps["doors"]["d"]
        y1 = game.maps["maze_box"][3]
        self.step(game, (dx, y1 + 25), frames=15)                    # just out through door d
        self.assertEqual(game.state, RETURN)
        self.assertIn("return lane", game.log.events[-2][1])

    def test_return_leg_ends_when_the_marble_enters_the_maze(self):
        game = self.new_game()
        self.start(game, ["a", "d", "b"])
        self.step(game, self.maps["doors"]["d"], key=ord("n"))       # skip the maze leg
        self.assertEqual(game.state, RETURN)
        bx, by = self.maps["doors"]["b"]
        self.step(game, (bx, by + 45), frames=15)                    # already inside, past door b
        self.assertEqual(game.state, END_GAME)
        self.assertIn("into the maze", game.log.events[-2][1])

    def test_leg_ends_at_the_goal_door(self):
        game = self.new_game()
        self.start(game, ["a", "d", "b"])
        self.step(game, self.maps["doors"]["d"], key=ord("n"))
        bx, by = self.maps["doors"]["b"]
        self.step(game, (bx + 20, by - 20), frames=20)               # in the lane, near door b
        self.assertEqual(game.state, END_GAME)
        self.assertIn("at door b", game.log.events[-2][1])

    def test_marble_near_another_door_does_not_end_the_leg(self):
        game = self.new_game()
        self.start(game, ["a", "d", "c"])
        self.step(game, self.maps["doors"]["d"], key=ord("n"))
        ax, ay = self.maps["doors"]["a"]
        self.step(game, (ax, ay + 40), frames=20)                    # in the maze, through door a
        self.assertEqual(game.state, RETURN)

    def test_next_leg_is_planned_from_the_marble(self):
        game = self.new_game()
        self.start(game, ["a", "d", "b"])
        p = (self.maps["doors"]["d"][0] - 60, game.maps["maze_box"][3] + 25)   # return lane
        self.step(game, p, frames=15)
        self.assertEqual(game.state, RETURN)
        start = game.leg.path[0]
        self.assertLess(np.hypot(start[0] - p[0], start[1] - p[1]), 30)

    def test_escape_ends_the_game(self):
        game = self.new_game()
        self.start(game, ["a", "d"])
        self.step(game, self.maps["doors"]["a"], key=KEY_ESC)
        self.assertEqual(game.state, END_GAME)
        self.assertIn("0/1 legs", game.message)

    def test_quit_levels_the_platform(self):
        game = self.new_game()
        self.start(game, ["a", "d"])
        self.step(game, self.maps["doors"]["a"], frames=5)
        self.step(game, self.maps["doors"]["a"], key=ord("q"))
        self.assertTrue(game.quit)
        self.assertEqual(self.bridge.sent[-1], (0.0, 0.0))

    def test_hud_runs(self):
        game = self.new_game()
        self.start(game, ["a", "d", "b"])
        self.assertEqual(game.draw(self.board).shape, self.board.shape)


class TestMarbleCircle(unittest.TestCase):

    def test_circle_is_drawn_where_the_marble_is_seen(self):
        cfg = load_config()
        geo = (np.array([337.0, 338.0]), 253.0)
        with mock.patch.object(bt, "camera_geometry", return_value=geo):
            for seen in ((60, 60), (129, 48), (600, 620)):
                depth = cfg["tracker"]["wall_height_mm"] - cfg["tracker"]["ball_diameter_mm"] / 2
                pos = bt.correct_parallax(seen, *geo, depth)
                self.assertGreater(np.hypot(*(pos - seen)), 10)          # the control position is shifted
                np.testing.assert_allclose(bt.apparent_px(pos, cfg), seen, atol=1e-6)

    def test_same_position_without_homography(self):
        with mock.patch.object(bt, "camera_geometry", return_value=None):
            self.assertEqual(bt.apparent_px((10, 20), load_config()), (10.0, 20.0))


if __name__ == "__main__":
    unittest.main()
