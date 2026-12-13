"""Tests for solver/vision/homography.py (red-corner homography, no ArUco).

Run live camera check directly (Run button in IDE):
    python tests/test_homography.py
    python tests/test_homography.py --camera 1
    python tests/test_homography.py --image experiments/board.png

Run unit tests on synthetic images (no camera):
    python tests/test_homography.py --unit
    python -m unittest tests.test_homography -v

Live window keys:  q quit   r reset tracking   s save raw + rectified frame to experiments/
"""
import argparse
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SOLVER_DIR = REPO / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402

CAMERA_SIZE = (1280, 720)
RED, BLUE, GREEN, FLOOR = (0, 0, 220), (160, 40, 0), (0, 190, 0), (35, 35, 35)
CORNER_TOL_PX = 2.0          # max corner error accepted on synthetic images (camera px)
TRACK_TOL_PX = 3.0           # tracked corners: mean of the 5 outermost pixels, slightly biased
JITTER_FRAMES = 30           # frames used for the live corner jitter


# --------------------------------------------------------------------------- synthetic scene
def make_canvas(config: dict) -> np.ndarray:
    """Rectified board as the camera should see it: dark floor, blue return walls, red maze
    rectangle (outer corners at red_corner_dst_px) with entrance/exit gaps, a green ball."""
    b = config["board"]
    w, h = int(b["canvas_width"]), int(b["canvas_height"])
    ppm = np.ptp(np.array(b["aruco_dst_pts"])[:, 0]) / float(b["width_mm"])
    wall = int(round(float(b["wall_thickness_mm"]) * ppm))
    gap = int(round(20.0 * ppm))                       # 20 mm corridor
    c = np.full((h, w, 3), FLOOR, np.uint8)
    cv2.rectangle(c, (20, 20), (620, 641), BLUE, wall)
    (x0, y0), _, (x1, y1), _ = [tuple(int(round(v)) for v in p) for p in b["red_corner_dst_px"]]
    cv2.rectangle(c, (x0, y0), (x1, y1), RED, -1)
    cv2.rectangle(c, (x0 + wall, y0 + wall), (x1 - wall, y1 - wall), FLOOR, -1)
    xm = (x0 + x1) // 2
    c[y1 - wall + 1:y1 + 1, xm - gap // 2:xm + gap // 2] = FLOOR    # exit (bottom)
    for xe in (x0 + 70, xm, x1 - 70):                                # entrances (top = front)
        c[y0:y0 + wall, xe - gap // 2:xe + gap // 2] = FLOOR
    for k in range(1, 5):                                            # some inner walls
        y = y0 + k * (y1 - y0) // 5
        xa, xb = (x0, x1 - 120) if k % 2 else (x0 + 120, x1)
        cv2.rectangle(c, (xa, y), (xb, y + wall), RED, -1)
    cv2.circle(c, (xm, (y0 + y1) // 2), int(b["ball_radius_px"]), GREEN, -1)
    return c


def camera_view(canvas: np.ndarray, quad: np.ndarray, noise: float = 4.0, seed: int = 0):
    """Projects the canvas into a 1280x720 camera image; `quad` = where the canvas corners land.
    Returns (image, H_true) with H_true: canvas -> camera."""
    h, w = canvas.shape[:2]
    H_true = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(quad))
    img = cv2.warpPerspective(canvas, H_true, CAMERA_SIZE, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
    rng = np.random.default_rng(seed)
    img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img, H_true


BASE_QUAD = np.float32([[400, 80], [900, 95], [930, 660], [370, 640]])   # mild perspective


def true_corners(config: dict, H_true: np.ndarray) -> np.ndarray:
    dst = np.float32(config["board"]["red_corner_dst_px"]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(dst, H_true).reshape(4, 2)


# --------------------------------------------------------------------------- unit tests
class HomographyTestCase(unittest.TestCase):

    def setUp(self):
        self.cfg = load_config()
        self.cfg["homography"]["corner_rotation"] = 0
        self.canvas = make_canvas(self.cfg)
        hg.reset_homography()

    def assertCornersClose(self, found, expected, tol=CORNER_TOL_PX):
        err = np.linalg.norm(np.asarray(found) - np.asarray(expected), axis=1).max()
        self.assertLess(err, tol, f"corner error {err:.2f} px")


class TestFullSearch(HomographyTestCase):

    def test_corners_found_in_order(self):
        img, H_true = camera_view(self.canvas, BASE_QUAD)
        hg.compute_homography(img, self.cfg)
        self.assertEqual(hg.get_status(), "full")
        self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true))

    def test_H_maps_camera_corners_to_canvas_targets(self):
        img, H_true = camera_view(self.canvas, BASE_QUAD)
        H = hg.compute_homography(img, self.cfg)
        mapped = cv2.perspectiveTransform(true_corners(self.cfg, H_true).reshape(-1, 1, 2), H).reshape(4, 2)
        self.assertCornersClose(mapped, self.cfg["board"]["red_corner_dst_px"], tol=3.0)

    def test_warp_puts_red_walls_where_expected(self):
        img, _ = camera_view(self.canvas, BASE_QUAD)
        warped = hg.warp_board(img, hg.compute_homography(img, self.cfg), self.cfg)
        self.assertEqual(warped.shape, self.canvas.shape)
        red_seen = hg._red_mask(warped, self.cfg) > 0
        red_true = hg._red_mask(self.canvas, self.cfg) > 0
        k = np.ones((5, 5), np.uint8)   # 2 px tolerance
        iou = (cv2.dilate(red_seen.astype(np.uint8), k) & cv2.dilate(red_true.astype(np.uint8), k)).sum() / \
              (cv2.dilate(red_seen.astype(np.uint8), k) | cv2.dilate(red_true.astype(np.uint8), k)).sum()
        self.assertGreater(iou, 0.9)

    def test_camera_rotated_90_auto_orients(self):
        quad = np.roll(BASE_QUAD, -1, axis=0)    # canvas TL lands at the image top-right (90 deg)
        img, H_true = camera_view(self.canvas, quad)
        hg.compute_homography(img, self.cfg)
        self.assertEqual(hg.get_orientation_shift(), 1)
        self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true))

    def test_arbitrary_angle_auto_orients(self):
        c = BASE_QUAD.mean(axis=0)
        a = np.radians(35)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        quad = (BASE_QUAD - c) @ R.T + c
        img, _ = camera_view(self.canvas, quad)
        warped = hg.warp_board(img, hg.compute_homography(img, self.cfg), self.cfg)
        red_seen = hg._red_mask(warped, self.cfg) > 0
        red_true = hg._red_mask(self.canvas, self.cfg) > 0
        k = np.ones((5, 5), np.uint8)
        iou = (cv2.dilate(red_seen.astype(np.uint8), k) & cv2.dilate(red_true.astype(np.uint8), k)).sum() / \
              (cv2.dilate(red_seen.astype(np.uint8), k) | cv2.dilate(red_true.astype(np.uint8), k)).sum()
        self.assertGreater(iou, 0.9)

    def test_no_red_raises(self):
        with self.assertRaises(RuntimeError):
            hg.compute_homography(np.full((720, 1280, 3), 90, np.uint8), self.cfg)


class TestTracking(HomographyTestCase):

    def test_tracks_a_tilting_board(self):
        """30 frames with the board moving up to ~15 px (platform tilting under a tripod camera)."""
        for i in range(30):
            a = 2 * np.pi * i / 30
            quad = BASE_QUAD + np.float32([[12 * np.sin(a), 6 * np.cos(a)], [10 * np.sin(a), -8 * np.cos(a)],
                                           [-12 * np.sin(a), -6 * np.cos(a)], [-10 * np.sin(a), 8 * np.cos(a)]])
            img, H_true = camera_view(self.canvas, quad, seed=i)
            hg.compute_homography(img, self.cfg)
            self.assertEqual(hg.get_status(), "full" if i == 0 else "tracked", f"frame {i}")
            self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true), tol=TRACK_TOL_PX)

    def test_lost_frame_keeps_last_H(self):
        img, _ = camera_view(self.canvas, BASE_QUAD)
        H1 = hg.compute_homography(img, self.cfg)
        H2 = hg.compute_homography(np.full((720, 1280, 3), 90, np.uint8), self.cfg)
        self.assertEqual(hg.get_status(), "held")
        np.testing.assert_array_equal(H1, H2)

    def test_hand_over_a_corner_while_tracking(self):
        img, H_true = camera_view(self.canvas, BASE_QUAD)
        hg.compute_homography(img, self.cfg)
        for box in [(330, 40, 470, 200), (820, 560, 1000, 720)]:          # TL and BR corners hidden
            hand = img.copy()
            cv2.rectangle(hand, box[:2], box[2:], (150, 180, 220), -1)
            hg.compute_homography(hand, self.cfg)
            self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true))

    def test_hand_over_a_corner_at_start(self):
        img, H_true = camera_view(self.canvas, BASE_QUAD)
        cv2.rectangle(img, (300, 20), (520, 240), (150, 180, 220), -1)
        hg.compute_homography(img, self.cfg)
        self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true))

    def test_big_jump_recovers_with_full_search(self):
        img, _ = camera_view(self.canvas, BASE_QUAD)
        hg.compute_homography(img, self.cfg)
        img2, H_true2 = camera_view(self.canvas, BASE_QUAD + np.float32([120, 40]))  # far outside the windows
        hg.compute_homography(img2, self.cfg)
        self.assertEqual(hg.get_status(), "full")
        self.assertCornersClose(hg.get_last_corners(), true_corners(self.cfg, H_true2))


# --------------------------------------------------------------------------- live test
class TestRobustStart(HomographyTestCase):

    def test_quad_must_have_the_board_proportions(self):
        dst = np.float32(self.cfg["board"]["red_corner_dst_px"])
        self.assertTrue(hg.quad_is_board(dst, self.cfg))
        squashed = dst.copy()
        squashed[:, 1] *= 0.6                           # part of the walls not detected
        self.assertFalse(hg.quad_is_board(squashed, self.cfg))

    def test_orientation_needs_several_frames(self):
        hg.reset_homography()
        self.assertFalse(hg.orientation_confirmed())


def draw_overlays(img: np.ndarray, warped: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Returns (camera_view, warped_view) as two separate images so both fit on screen."""
    view = img.copy()
    corners = hg.get_last_corners()
    if corners is not None:
        cv2.polylines(view, [corners.astype(np.int32)], True, (0, 255, 255), 2)
        for i, (x, y) in enumerate(corners):
            cv2.circle(view, (int(x), int(y)), 8, (0, 255, 255) if i == 0 else (255, 0, 255), 2)
            cv2.putText(view, ["TL", "TR", "BR", "BL"][i], (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    b = cfg["board"]
    ppm = np.ptp(np.array(b["aruco_dst_pts"])[:, 0]) / float(b["width_mm"])
    w = warped.copy()
    step = 20.0 * ppm
    for k in range(int(w.shape[1] / step) + 1):
        cv2.line(w, (int(20 + k * step), 0), (int(20 + k * step), w.shape[0]), (80, 80, 80), 1)
    for k in range(int(w.shape[0] / step) + 1):
        cv2.line(w, (0, int(20 + k * step)), (w.shape[1], int(20 + k * step)), (80, 80, 80), 1)
    cv2.polylines(w, [np.int32(b["red_corner_dst_px"])], True, (0, 255, 0), 1)

    cam_small = cv2.resize(view, (854, 480))
    return cam_small, w


def run_live(cfg: dict, camera_id: int | None, image_path: str | None) -> int:
    cap = None if image_path else open_camera(cfg, camera_id)
    still = cv2.imread(image_path) if image_path else None
    if image_path and still is None:
        print(f"Cannot read {image_path}")
        return 1
    out_dir = REPO / "experiments"
    stats = {"tracked": 0, "full": 0, "held": 0, "error": 0}
    times, history = [], []
    t_start = time.monotonic()
    try:
        while True:
            if still is not None:
                frame = still.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed")
                    break
            frame = hg.apply_calibration(frame, cfg)
            t0 = time.perf_counter()
            try:
                H = hg.compute_homography(frame, cfg)
                stats[hg.get_status()] += 1
            except RuntimeError as e:
                stats["error"] += 1
                cv2.imshow("1. Camara + Esquinas", cv2.resize(frame, (854, 480)))
                print(e)
                if (cv2.waitKey(30) & 0xFF) == ord("q"):
                    break
                continue
            times.append((time.perf_counter() - t0) * 1000)
            corners = hg.get_last_corners()
            history = (history + [corners])[-JITTER_FRAMES:]
            warped = hg.warp_board(frame, H, cfg)
            cam_view, warped_view = draw_overlays(frame, warped, cfg)
            n = sum(stats.values())
            jitter = np.std(np.array(history), axis=0).max() if len(history) > 2 else 0.0
            text = (f"{hg.get_status():7s}  H {np.mean(times[-30:]):.1f} ms  "
                    f"fps {n / (time.monotonic() - t_start):.1f}  jitter {jitter:.2f} px  "
                    f"held {stats['held']} err {stats['error']}")
            cv2.putText(cam_view, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow("1. Camara + Esquinas", cam_view)
            cv2.imshow("2. Homografia Rectificada (640x661)", warped_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                hg.reset_homography()
                history = []
            if key == ord("s"):
                out_dir.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(out_dir / f"board_raw_{stamp}.png"), frame)
                cv2.imwrite(str(out_dir / f"board_warped_{stamp}.png"), warped)
                print(f"Saved experiments/board_*_{stamp}.png")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    n = sum(stats.values())
    if n:
        print(f"\nFrames: {n}   tracked {stats['tracked'] / n:.0%}   full search {stats['full'] / n:.0%}   "
              f"held (lost) {stats['held'] / n:.0%}   not found {stats['error'] / n:.0%}")
    if times:
        print(f"compute_homography: mean {np.mean(times):.1f} ms   max {np.max(times):.1f} ms")
    if len(history) > 2:
        print(f"Corner jitter (std over last {len(history)} frames): "
              f"{np.std(np.array(history), axis=0).max():.2f} px")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Red-corner homography: live check or unit tests.")
    parser.add_argument("--unit", action="store_true", help="run synthetic unit tests instead of live camera")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--image", default=None, help="run on a saved image instead of the camera")
    args, remaining = parser.parse_known_args()
    if args.unit:
        return 0 if unittest.main(argv=[sys.argv[0]] + remaining, exit=False).result.wasSuccessful() else 1
    return run_live(load_config(), args.camera, args.image)


if __name__ == "__main__":
    sys.exit(main())