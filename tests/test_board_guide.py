"""Tests for solver/vision/board_guide.py on synthetic camera images (no camera).

From the repository root:
    python -m unittest tests.test_board_guide -v

Live check with the camera: python solver/vision/board_guide.py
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

from tests.test_homography import CAMERA_SIZE, make_canvas  # noqa: E402
from utils import load_config  # noqa: E402
from vision import board_guide as bg  # noqa: E402
from vision import homography as hg  # noqa: E402


def render(canvas: np.ndarray, config: dict, board_quad: np.ndarray, seed: int = 0) -> np.ndarray:
    """Camera image where the board outline (aruco_dst_pts) lands on `board_quad`."""
    outline = np.float32(config["board"]["aruco_dst_pts"])
    H = cv2.getPerspectiveTransform(outline, np.float32(board_quad))
    img = cv2.warpPerspective(canvas, H, CAMERA_SIZE, borderValue=(60, 110, 160))
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


class BoardGuideTestCase(unittest.TestCase):

    def setUp(self):
        self.cfg = load_config()
        self.cfg["homography"].update(corner_rotation=0, guide_px_per_mm=2.5,
                                      guide_center_px=[640, 360], guide_tolerance_px=20)
        self.canvas = make_canvas(self.cfg)
        self.target = bg.target_layout(self.cfg, CAMERA_SIZE)
        hg.reset_homography()

    def check(self, board_quad):
        hg.reset_homography()
        return bg.check_placement(render(self.canvas, self.cfg, board_quad), self.cfg)


class TestTarget(BoardGuideTestCase):

    def test_target_size_and_centre(self):
        b = self.target["board"]
        w = np.linalg.norm(b[1] - b[0]) / 2.5
        h = np.linalg.norm(b[3] - b[0]) / 2.5
        self.assertAlmostEqual(w, self.cfg["board"]["width_mm"], delta=1.0)
        self.assertAlmostEqual(h, self.cfg["board"]["height_mm"], delta=1.0)
        np.testing.assert_allclose(b.mean(axis=0), [640, 360], atol=0.5)
        self.assertTrue((b >= 0).all() and (b[:, 0] < 1280).all() and (b[:, 1] < 720).all())

    def test_entrances_at_the_top_and_rotation_2_flips_them(self):
        self.assertLess(self.target["entrances"][1], self.target["exit"][1])     # front at the top
        self.cfg["homography"]["corner_rotation"] = 2
        t = bg.target_layout(self.cfg, CAMERA_SIZE)
        self.assertGreater(t["entrances"][1], t["exit"][1])


class TestPlacement(BoardGuideTestCase):

    def test_on_target_is_ready(self):
        res = self.check(self.target["board"])
        self.assertTrue(res["found"])
        self.assertLess(res["max_error_px"], 5)
        self.assertTrue(res["orientation"]["ok"])
        self.assertTrue(res["ready"], res["hints"])

    def test_shifted_board_asks_to_move_left_and_up(self):
        res = self.check(self.target["board"] + np.float32([60, 40]))
        self.assertFalse(res["ready"])
        text = " ".join(res["hints"])
        self.assertIn("LEFT", text)
        self.assertIn("UP", text)

    def test_too_big_asks_to_raise_camera(self):
        c = self.target["board"].mean(axis=0)
        res = self.check(c + 1.12 * (self.target["board"] - c))
        self.assertFalse(res["ready"])
        self.assertIn("RAISE", " ".join(res["hints"]))
        self.assertAlmostEqual(res["scale"], 1.12, delta=0.02)

    def test_slightly_turned_board(self):
        c = self.target["board"].mean(axis=0)
        a = np.radians(4)                                    # 4 deg clockwise in the image
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        res = self.check((self.target["board"] - c) @ R.T + c)
        self.assertAlmostEqual(res["angle_deg"], 4, delta=0.7)
        self.assertIn("counter-clockwise", " ".join(res["hints"]))

    def test_board_upside_down_is_detected(self):
        res = self.check(np.roll(self.target["board"], 2, axis=0))   # same place, turned 180 deg
        o = res["orientation"]
        self.assertFalse(o["ok"])
        self.assertEqual(o["entrance_side"], "bottom")
        self.assertEqual(o["board_turns_cw"], 2)
        self.assertEqual(o["suggested_rotation"], 2)
        self.assertFalse(res["ready"])
        self.assertIn("WRONG ORIENTATION", res["hints"][0])

    def test_suggested_rotation_fixes_a_90_deg_camera(self):
        c = self.target["board"].mean(axis=0)
        quad = c + bg._rotate_cw(self.target["board"] - c, 1)        # board turned 90 deg clockwise
        o = self.check(quad)["orientation"]
        self.assertEqual(o["entrance_side"], "right")
        self.assertEqual(o["board_turns_cw"], 3)
        self.cfg["homography"]["corner_rotation"] = o["suggested_rotation"]
        self.assertTrue(self.check(quad)["orientation"]["ok"])

    def test_no_board_gives_a_hint(self):
        res = bg.check_placement(np.full((720, 1280, 3), 90, np.uint8), self.cfg)
        self.assertFalse(res["found"])
        self.assertFalse(res["ready"])
        self.assertIn("not found", res["hints"][0])

    def test_draw_guide_runs(self):
        img = render(self.canvas, self.cfg, self.target["board"])
        res = bg.check_placement(img, self.cfg)
        self.assertEqual(bg.draw_guide(img, res).shape, img.shape)


if __name__ == "__main__":
    unittest.main()
