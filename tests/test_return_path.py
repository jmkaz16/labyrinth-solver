"""Maze path and return path between the 4 doors (map_builder + A*), no camera.

From the repository root:
    python -m unittest tests.test_return_path -v

A game: ENTRANCE -> EXIT through the maze (build_occupancy_grid), then the marble goes back
from that EXIT to the NEW ENTRANCE along the return lane (build_return_grid), never through
the maze. Checked on the synthetic board and on the real photos in experiments/ (skipped if
they are missing).
"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOLVER_DIR = REPO / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tests.test_homography import FLOOR, make_canvas  # noqa: E402
from utils import load_config  # noqa: E402
from planning import astar  # noqa: E402
from vision import door_selector as ds  # noqa: E402
from vision import homography as hg  # noqa: E402
from vision import map_builder as mb  # noqa: E402

REAL_CAPTURES = ["board_raw_20261207_142321.png"]     # same capture as tests/test_map_builder.py
WHITE_FLOOR = (235, 235, 235)       # the return lane must be white floor (hsv_ranges.floor_white)
TOP, BOTTOM = (0, 1, 2), 3          # door indices (doors.positions_px order)


class ReturnPathCase:
    """Checks shared by the synthetic and the real boards. setUp must set cfg and warped."""

    def setUp_maps(self):
        self.doors = ds.door_positions(self.warped, self.cfg)
        self.grid, _ = mb.build_occupancy_grid(self.warped, self.cfg)
        self.grid_return = mb.build_return_grid(self.warped, self.cfg)
        red = mb._segment(self.warped, self.cfg)["red"]
        self.box = mb._maze_box(red, mb._wall_band_px(self.cfg) ** 2)
        self.band = mb._wall_band_px(self.cfg)

    def inside_maze(self, p, margin: float) -> bool:
        x0, y0, x1, y1 = self.box
        return x0 + margin < p[0] < x1 - margin and y0 + margin < p[1] < y1 - margin

    def test_maze_path_from_every_entrance_to_the_exit(self):
        for i in TOP:
            with self.subTest(entrance=i):
                path = astar.plan_path(self.grid, self.doors[i], self.doors[BOTTOM])
                self.assertGreater(len(path), 10)
                margin = -int(self.cfg["board"]["grid_cell_px"])
                self.assertTrue(all(self.inside_maze(p, margin) for p in path))

    def test_return_path_from_the_exit_to_every_entrance(self):
        cell = int(self.cfg["board"]["grid_cell_px"])
        for i in TOP:
            with self.subTest(new_entrance=i):
                path = astar.plan_path(self.grid_return, self.doors[BOTTOM], self.doors[i])
                self.assertGreater(len(path), 10)
                inner = [p for p in path if self.inside_maze(p, self.band + cell)]
                self.assertEqual(inner, [], "the return path goes through the maze")

    def test_return_between_front_doors(self):
        """Exit at a front door, new entrance at another front door (along the top lane)."""
        path = astar.plan_path(self.grid_return, self.doors[2], self.doors[0])
        self.assertGreater(len(path), 5)

    def test_whole_game_entrance_exit_new_entrance(self):
        a, b, c = self.doors[0], self.doors[BOTTOM], self.doors[2]
        maze = astar.plan_path(self.grid, a, b)
        back = astar.plan_path(self.grid_return, b, c)
        self.assertTrue(maze and back)
        tol = 2 * int(self.cfg["board"]["grid_cell_px"]) + self.band
        self.assertLess(np.hypot(maze[-1][0] - back[0][0], maze[-1][1] - back[0][1]), 2 * tol)


class TestSyntheticBoard(ReturnPathCase, unittest.TestCase):

    def setUp(self):
        self.cfg = load_config()
        self.warped = make_canvas(self.cfg)
        floor = (self.warped == FLOOR).all(axis=2)
        self.warped[floor] = WHITE_FLOOR                # the real board floor is white
        self.setUp_maps()


def _real_case(name):
    path = REPO / "experiments" / name

    @unittest.skipUnless(path.exists(), f"needs experiments/{name}")
    class TestRealBoard(ReturnPathCase, unittest.TestCase):

        def setUp(self):
            self.cfg = load_config()
            hg.reset_homography()
            frame = hg.apply_calibration(cv2.imread(str(path)), self.cfg)
            self.warped = hg.warp_board(frame, hg.compute_homography(frame, self.cfg), self.cfg)
            self.setUp_maps()

        def test_full_inflation_blocks_the_narrow_lane(self):
            """Why board.return_inflation_px exists: the lane is about one marble wide."""
            self.cfg["board"]["return_inflation_px"] = self.cfg["board"]["wall_inflation_px"]
            g = mb.build_return_grid(self.warped, self.cfg)
            self.assertEqual(astar.plan_path(g, self.doors[BOTTOM], self.doors[0]), [])

    TestRealBoard.__name__ = TestRealBoard.__qualname__ = "TestRealBoard_" + name[10:-4]
    return TestRealBoard


for _name in REAL_CAPTURES:
    globals()["TestRealBoard_" + _name[10:-4]] = _real_case(_name)


if __name__ == "__main__":
    unittest.main()
