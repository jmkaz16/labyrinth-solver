"""Tests for solver/vision/board_guide.py (live camera sequence + synthetic unit tests).

Run full live sequence directly (Run button in IDE):
    python tests/test_board_guide.py
    python tests/test_board_guide.py --camera 1
    python tests/test_board_guide.py --image experiments/board_raw_xxx.png

Run unit tests (no camera):
    python tests/test_board_guide.py --unit
    python -m unittest tests.test_board_guide -v
"""
import argparse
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

from tests.test_homography import CAMERA_SIZE, draw_overlays, make_canvas  # noqa: E402
from utils import load_config, open_camera  # noqa: E402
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
                                      guide_center_px=[640, 360], guide_tolerance_px=25,
                                      guide_scale_min=0.7, guide_scale_max=1.3)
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

    def test_entrances_at_the_top_by_default(self):
        self.assertLess(self.target["entrances"][1], self.target["exit"][1])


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

    def scaled(self, k):
        c = self.target["board"].mean(axis=0)
        return self.check(c + k * (self.target["board"] - c))

    def test_camera_height_is_not_critical(self):
        for k in (0.75, 0.85, 1.0, 1.1, 1.2):
            with self.subTest(scale=k):
                res = self.scaled(k)
                self.assertAlmostEqual(res["scale"], k, delta=0.02)
                self.assertTrue(res["orientation"]["ok"])
                self.assertTrue(res["ready"], res["hints"])

    def test_board_out_of_the_image_asks_to_raise_camera(self):
        res = self.scaled(1.27)                              # blue lane cut, red maze still in view
        self.assertTrue(res["found"])
        self.assertIn("RAISE", " ".join(res["hints"]))

    def test_board_upside_down_auto_aligns_to_top(self):
        res = self.check(np.roll(self.target["board"], 2, axis=0))   # 180 deg
        self.assertTrue(res["found"])
        self.assertTrue(res["orientation"]["ok"])
        self.assertEqual(res["orientation"]["entrance_side"], "top")
        self.assertTrue(res["ready"], res["hints"])

    def test_arbitrary_angle_board_auto_aligns_to_top(self):
        c = self.target["board"].mean(axis=0)
        quad = c + bg._rotate_rad(self.target["board"] - c, np.radians(37))
        res = self.check(quad)
        self.assertTrue(res["found"])
        self.assertTrue(res["orientation"]["ok"])
        self.assertEqual(res["orientation"]["entrance_side"], "top")
        self.assertTrue(res["ready"], res["hints"])

    def test_too_small_asks_to_lower_camera(self):
        res = self.scaled(0.6)
        self.assertFalse(res["ready"])
        self.assertIn("LOWER", " ".join(res["hints"]))

    def test_slightly_turned_board_is_ready(self):           # any angle is accepted
        c = self.target["board"].mean(axis=0)
        a = np.radians(4)                                    # 4 deg clockwise in the image
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        res = self.check((self.target["board"] - c) @ R.T + c)
        self.assertTrue(res["ready"], res["hints"])

    def test_board_upside_down_is_auto_oriented(self):
        res = self.check(np.roll(self.target["board"], 2, axis=0))   # same place, turned 180 deg
        self.assertEqual(hg.get_orientation_shift(), 2)
        self.assertTrue(res["ready"], res["hints"])

    def test_board_turned_90_deg_is_auto_oriented(self):
        c = self.target["board"].mean(axis=0)
        res = self.check(c + bg._rotate_rad(self.target["board"] - c, np.pi / 2))
        self.assertEqual(hg.get_orientation_shift(), 1)
        self.assertTrue(res["ready"], res["hints"])

    def test_no_board_gives_a_hint(self):
        res = bg.check_placement(np.full((720, 1280, 3), 90, np.uint8), self.cfg)
        self.assertFalse(res["found"])
        self.assertFalse(res["ready"])
        self.assertIn("not found", res["hints"][0])

    def test_draw_guide_runs(self):
        img = render(self.canvas, self.cfg, self.target["board"])
        res = bg.check_placement(img, self.cfg)
        self.assertEqual(bg.draw_guide(img, res).shape, img.shape)


def run_live_sequence(camera_id: int | None = None, image_path: str | None = None) -> int:
    """Runs 1) run_board_guide and, once accepted, 2) live rectified homography in two windows."""
    cfg = load_config()
    still = cv2.imread(image_path) if image_path else None
    if image_path and still is None:
        print(f"Cannot read {image_path}")
        return 1
    cap = None if still is not None else open_camera(cfg, camera_id)

    try:
        print("=== PASO 1: board_guide (ENTER/SPACE aceptar cuando este en verde, F forzar, Q salir) ===")
        if not bg.run_board_guide(cap, cfg, still=still):
            print("Board placement cancelled")
            return 1
        print("Board placement accepted -> pasando a vista de homografia rectificada...")

        print("=== PASO 2: Homografia rectificada (Q salir, R reiniciar seguimiento) ===")
        while True:
            if still is not None:
                raw = still.copy()
            else:
                ok, raw = cap.read()
                if not ok:
                    print("Camera read failed")
                    break
            clean = hg.apply_calibration(raw, cfg)
            try:
                H = hg.compute_homography(clean, cfg)
                warped = hg.warp_board(clean, H, cfg)
                cam_view, warped_view = draw_overlays(clean, warped, cfg)
                cv2.putText(cam_view, f"status: {hg.get_status()} | shift: {hg.get_orientation_shift()}",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("1. Camara + Esquinas", cam_view)
                cv2.imshow("2. Homografia Rectificada (640x661)", warped_view)
            except RuntimeError as e:
                cv2.imshow("1. Camara + Esquinas", cv2.resize(clean, (854, 480)))
                print(e)

            key = cv2.waitKey(30 if still is not None else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                hg.reset_homography()
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Board guide live camera sequence or unit tests.")
    parser.add_argument("--unit", action="store_true", help="run synthetic unit tests instead of live camera")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--image", default=None, help="run sequence on a saved image")
    args, remaining = parser.parse_known_args()
    if args.unit:
        sys.exit(0 if unittest.main(argv=[sys.argv[0]] + remaining, exit=False).result.wasSuccessful() else 1)
    sys.exit(run_live_sequence(args.camera, args.image))