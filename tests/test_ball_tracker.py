"""Tests for solver/vision/ball_tracker.py.

From the repository root:

  Unit tests on synthetic canvases (no camera):
      python -m unittest tests.test_ball_tracker -v

  Live test with the camera (board placed, marble on it):
      python tests/test_ball_tracker.py --live
      python tests/test_ball_tracker.py --live --camera 0
      python tests/test_ball_tracker.py --image experiments/board_raw_xxx.png

  Live window keys:  q quit   r reset track   m show/hide the green mask   p parallax on/off
                     s save frame to experiments/
  Left: rectified canvas with the marble (circle), its velocity (arrow, 0.2 s ahead), the last
  second of trail and, in cyan, the marble as the camera sees it (before the parallax correction).
  The yellow circle is pushed away from the point under the camera: that is where the marble
  really is on the floor, measured against the wall tops (the plane of the homography).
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
for p in (SOLVER_DIR, REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tests.test_homography import FLOOR, GREEN, make_canvas  # noqa: E402
from utils import load_config, open_camera  # noqa: E402
from vision import ball_tracker as bt  # noqa: E402
from vision import homography as hg  # noqa: E402

WHITE = (235, 235, 235)
DT = 1.0 / 30


def empty_board(config: dict) -> np.ndarray:
    """Synthetic canvas with a white floor and no marble."""
    c = make_canvas(config)
    b = config["board"]
    (x0, y0), _, (x1, y1), _ = [tuple(int(round(v)) for v in p) for p in b["red_corner_dst_px"]]
    cv2.circle(c, ((x0 + x1) // 2, (y0 + y1) // 2), int(b["ball_radius_px"]) + 3, FLOOR, -1)  # remove its ball
    c[(c == FLOOR).all(axis=2)] = WHITE
    return c


def with_ball(board: np.ndarray, config: dict, xy, seed: int = 0, highlight: bool = True) -> np.ndarray:
    img = board.copy()
    r = int(config["board"]["ball_radius_px"])
    # draw at 4x for a sub-pixel accurate disc
    cv2.circle(img, (int(round(xy[0] * 4)), int(round(xy[1] * 4))), r * 4, GREEN, -1, cv2.LINE_AA, shift=2)
    if highlight:                                  # specular highlight of a glossy marble
        cv2.circle(img, (int(xy[0] - r / 3), int(xy[1] - r / 3)), r // 4, (250, 250, 250), -1)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


class TrackerTestCase(unittest.TestCase):

    def setUp(self):
        self.cfg = load_config()
        self.cfg["hsv_ranges"]["ball_green"] = {"h_min": 40, "s_min": 80, "v_min": 50,
                                                "h_max": 85, "s_max": 255, "v_max": 255}
        self.cfg.setdefault("tracker", {})["parallax_correction"] = False
        self.board = empty_board(self.cfg)
        self.valid = bt.default_valid_mask(self.cfg)
        bt.reset_tracker()
        hg.reset_homography()

    def track(self, img, t):
        return bt.track_ball(img, self.valid, self.cfg, t=t)


class TestDetection(TrackerTestCase):

    def test_finds_the_marble_with_subpixel_accuracy(self):
        for i, xy in enumerate([(150.3, 140.7), (330.0, 330.0), (480.6, 520.2), (110.0, 600.5)]):
            bt.reset_tracker()
            found, pos, vel = self.track(with_ball(self.board, self.cfg, xy, seed=i), t=0.0)
            self.assertTrue(found, xy)
            self.assertLess(np.hypot(pos[0] - xy[0], pos[1] - xy[1]), 1.0, (xy, pos))
            self.assertEqual(vel, (0.0, 0.0))

    def test_no_marble_follows_the_contract(self):
        self.assertEqual(self.track(self.board, t=0.0), (False, (0.0, 0.0), (0.0, 0.0)))

    def test_ignores_green_that_is_not_a_marble(self):
        img = with_ball(self.board, self.cfg, (300, 300))
        cv2.rectangle(img, (150, 200), (260, 215), GREEN, -1)       # long green strip (ruler)
        cv2.circle(img, (450, 450), 5, GREEN, -1)                   # small green dot
        cv2.circle(img, (8, 330), 22, GREEN, -1)                    # marble-like, outside the board
        found, pos, _ = self.track(img, t=0.0)
        self.assertTrue(found)
        self.assertLess(np.hypot(pos[0] - 300, pos[1] - 300), 1.0)
        self.assertEqual(len(bt.get_debug()["candidates"]), 1)

    def test_marble_partly_hidden_by_a_wall(self):
        xy = (200.0, 300.0)
        img = with_ball(self.board, self.cfg, xy)
        cv2.rectangle(img, (175, 280), (188, 330), (40, 40, 225), -1)   # red wall over its left edge
        found, pos, _ = self.track(img, t=0.0)
        self.assertTrue(found)
        self.assertLess(np.hypot(pos[0] - xy[0], pos[1] - xy[1]), 6.0)


    def test_big_highlight_on_the_edge_does_not_move_the_centre(self):
        """A glossy marble: the shine is not green, so part of the marble is missing in the mask."""
        xy, r = np.array([300.0, 300.0]), int(self.cfg["board"]["ball_radius_px"])
        for hr in (8, 12, 17):                                   # highlight radius (px)
            bt.reset_tracker()
            img = with_ball(self.board, self.cfg, xy, highlight=False)
            cv2.circle(img, (int(xy[0] - r + 0.9 * hr), int(xy[1] - 0.3 * r)), hr, (250, 250, 250), -1)
            found, pos, _ = self.track(img, t=0.0)
            self.assertTrue(found, f"highlight {hr} px")
            self.assertLess(np.hypot(*(np.array(pos) - xy)), 1.0, f"highlight {hr} px")

    def test_marble_40_percent_hidden_by_a_wall(self):
        xy = np.array([300.0, 300.0])
        img = with_ball(self.board, self.cfg, xy)
        cv2.rectangle(img, (270, 270), (296, 330), (40, 40, 225), -1)   # hides 18 of its 44 px
        found, pos, _ = self.track(img, t=0.0)
        self.assertTrue(found)
        self.assertLess(np.hypot(*(np.array(pos) - xy)), 4.0)

    def test_rejects_green_blobs_of_the_wrong_size_or_shape(self):
        img = self.board.copy()
        r = int(self.cfg["board"]["ball_radius_px"])
        cv2.circle(img, (200, 200), int(1.6 * r), GREEN, -1)                       # too big
        cv2.circle(img, (450, 200), int(0.5 * r), GREEN, -1)                       # too small
        cv2.fillPoly(img, [np.int32([[300, 450], [345, 450], [322, 410]])], GREEN)  # triangle
        self.assertFalse(self.track(img, t=0.0)[0])
        self.assertEqual(bt.get_debug()["candidates"], [])


class TestShadows(TrackerTestCase):
    """The marble in the shadow of a wall or a hand: darker, same hue."""

    def setUp(self):
        super().setUp()
        self.cfg["hsv_ranges"]["ball_green"]["v_min"] = 168     # bright tuning, like colors_tuner

    @staticmethod
    def shade(img, centre, factor, blue=1.15):
        m = np.zeros(img.shape[:2], np.float32)
        cv2.circle(m, centre, 70, 1, -1)
        m = cv2.GaussianBlur(m, (41, 41), 0)[..., None]
        k = np.float32([factor * blue, factor, factor / blue])
        return np.clip(img * (1 - m) + img * k * m, 0, 255).astype(np.uint8)

    def test_marble_in_shadow_is_found(self):
        for factor in (0.75, 0.55, 0.4):
            with self.subTest(factor=factor):
                bt.reset_tracker()
                img = self.shade(with_ball(self.board, self.cfg, (300, 300)), (300, 300), factor)
                found, pos, _ = self.track(img, t=0.0)
                self.assertTrue(found)
                self.assertLess(np.hypot(pos[0] - 300, pos[1] - 300), 1.5, pos)

    def test_without_the_shadow_minimum_it_is_lost(self):
        self.cfg["tracker"]["shadow_v_min"] = 255
        img = self.shade(with_ball(self.board, self.cfg, (300, 300)), (300, 300), 0.55)
        self.assertFalse(self.track(img, t=0.0)[0])

    def test_shadows_alone_are_not_a_marble(self):
        img = self.board
        for c in [(150, 150), (300, 300), (500, 450), (100, 600)]:
            img = self.shade(img, c, 0.35)
        self.assertEqual(bt.find_candidates(img, self.valid, self.cfg), [])


class TestTracking(TrackerTestCase):

    def test_velocity_of_a_rolling_marble(self):
        v = np.array([240.0, -150.0])                                # px/s
        p0 = np.array([150.0, 450.0])
        for i in range(25):
            found, pos, vel = self.track(with_ball(self.board, self.cfg, p0 + v * i * DT, seed=i), t=i * DT)
            self.assertTrue(found)
        np.testing.assert_allclose(vel, v, rtol=0.08)
        self.assertLess(np.hypot(*(np.array(pos) - (p0 + v * 24 * DT))), 2.0)

    def test_keeps_the_track_when_another_green_blob_appears(self):
        for i in range(5):
            self.track(with_ball(self.board, self.cfg, (200 + 3 * i, 300)), t=i * DT)
        img = with_ball(self.board, self.cfg, (215, 300))
        cv2.circle(img, (500, 150), 26, GREEN, -1)                  # bigger marble-like blob far away
        found, pos, _ = self.track(img, t=5 * DT)
        self.assertTrue(found)
        self.assertLess(abs(pos[0] - 215), 3.0)

    def test_short_loss_then_far_reappearance(self):
        for i in range(3):
            self.track(with_ball(self.board, self.cfg, (200, 300)), t=i * DT)
        lost = self.cfg["tracker"].get("max_lost_frames", 10)
        for i in range(3, 4 + lost):                                 # hand over the marble
            self.assertFalse(self.track(self.board, t=i * DT)[0])
        found, pos, _ = self.track(with_ball(self.board, self.cfg, (500, 500)), t=(5 + lost) * DT)
        self.assertTrue(found)                                       # track dropped -> re-acquired
        self.assertLess(np.hypot(pos[0] - 500, pos[1] - 500), 1.0)


class TestParallax(TrackerTestCase):

    def setUp(self):
        super().setUp()
        self.cfg["tracker"]["parallax_correction"] = True
        # Pinhole camera looking straight down, HEIGHT mm above the homography plane
        self.height, self.nadir = 257.0, np.array([330.0, 340.0])
        K = np.asarray(self.cfg["camera"]["camera_matrix"], dtype=float)
        f, c = (K[0, 0] + K[1, 1]) / 2, K[:2, 2]
        b = self.cfg["board"]
        ppm = np.ptp(np.asarray(b["aruco_dst_pts"], dtype=float)[:, 0]) / b["width_mm"]
        s = f / self.height / ppm                                    # image px per canvas px
        A = np.array([[s, 0, c[0] - s * self.nadir[0]], [0, s, c[1] - s * self.nadir[1]], [0, 0, 1]])
        hg.LAST_H = np.linalg.inv(A)                                 # camera -> canvas
        dst = np.asarray(b["red_corner_dst_px"], dtype=float)
        hg._last_corners = (dst @ A[:2, :2].T + A[:2, 2]).astype(np.float32)

    def test_camera_geometry_from_the_homography(self):
        nadir, height = bt.camera_geometry(self.cfg)
        np.testing.assert_allclose(nadir, self.nadir, atol=0.5)
        self.assertAlmostEqual(height, self.height, delta=1.0)

    def test_marble_position_is_pushed_out_from_the_nadir(self):
        depth = 20.0 - 16.0 / 2
        true = np.array([560.0, 150.0])                              # near a corner: big effect
        seen = self.nadir + (true - self.nadir) * self.height / (self.height + depth)
        self.assertGreater(np.linalg.norm(true - seen), 8.0)       # parallax is several pixels
        found, pos, _ = self.track(with_ball(self.board, self.cfg, seen), t=0.0)
        self.assertTrue(found)
        self.assertLess(np.linalg.norm(np.array(pos) - true), 1.0)


# --------------------------------------------------------------------------- live test
def run_live(cfg: dict, camera_id: int | None, image_path: str | None) -> int:
    cap = None if image_path else open_camera(cfg, camera_id)
    still = cv2.imread(image_path) if image_path else None
    if image_path and still is None:
        print(f"Cannot read {image_path}")
        return 1
    valid = bt.default_valid_mask(cfg)
    n = n_found = 0
    times, trail = [], []
    show_mask = False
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
            t = time.monotonic()
            frame = hg.apply_calibration(frame, cfg)
            try:
                warped = hg.warp_board(frame, hg.compute_homography(frame, cfg), cfg)
            except RuntimeError as e:
                print(e)
                if (cv2.waitKey(30) & 0xFF) == ord("q"):
                    break
                continue
            t0 = time.perf_counter()
            found, pos, vel = bt.track_ball(warped, valid, cfg, t=t)
            times.append((time.perf_counter() - t0) * 1000)
            n += 1
            n_found += found
            view = warped.copy()
            r = int(cfg["board"]["ball_radius_px"])
            dbg = bt.get_debug()
            if found:
                trail = [(tt, p) for tt, p in trail if t - tt < 1.0] + [(t, pos)]
                for (_, a), (_, b2) in zip(trail[:-1], trail[1:]):
                    cv2.line(view, tuple(int(v) for v in a), tuple(int(v) for v in b2), (255, 0, 255), 2)
                if dbg.get("raw_px") is not None:
                    raw = tuple(int(v) for v in dbg["raw_px"])
                    cv2.circle(view, raw, r, (255, 255, 0), 1)
                    cv2.line(view, raw, (int(pos[0]), int(pos[1])), (255, 255, 0), 1)
                c = (int(pos[0]), int(pos[1]))
                cv2.circle(view, c, r, (0, 255, 255), 2)
                cv2.arrowedLine(view, c, (int(pos[0] + 0.2 * vel[0]), int(pos[1] + 0.2 * vel[1])),
                                (0, 0, 255), 2, tipLength=0.25)
            speed = float(np.hypot(*vel))
            text = [f"{'FOUND' if found else 'LOST '}  pos ({pos[0]:.1f}, {pos[1]:.1f})  "
                    f"speed {speed:.0f} px/s  parallax {'ON' if cfg.get('tracker', {}).get('parallax_correction', True) else 'OFF'}",
                    f"found {n_found / n:.0%}  track {np.mean(times[-30:]):.1f} ms  "
                    f"fps {n / (time.monotonic() - t_start):.1f}  candidates {len(dbg.get('candidates', []))}"]
            for i, s in enumerate(text):
                cv2.putText(view, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
                cv2.putText(view, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            if show_mask and dbg.get("mask") is not None:
                view = np.hstack([view, cv2.cvtColor(dbg["mask"], cv2.COLOR_GRAY2BGR)])
            cv2.imshow("ball tracker", view)
            key = cv2.waitKey(30 if still is not None else 1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                bt.reset_tracker()
                trail = []
            if key == ord("m"):
                show_mask = not show_mask
            if key == ord("p"):
                tc = cfg.setdefault("tracker", {})
                tc["parallax_correction"] = not tc.get("parallax_correction", True)
                bt.reset_tracker()
                print(f"parallax correction {'ON' if tc['parallax_correction'] else 'OFF'}")
            if key == ord("s"):
                out = REPO / "experiments"
                out.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(out / f"ball_raw_{stamp}.png"), frame)
                cv2.imwrite(str(out / f"ball_warped_{stamp}.png"), warped)
                print(f"Saved experiments/ball_*_{stamp}.png")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    if n:
        print(f"\nFrames: {n}   marble found {n_found / n:.0%}   "
              f"track_ball mean {np.mean(times):.1f} ms   max {np.max(times):.1f} ms")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Ball tracker: unit tests or live check.")
    parser.add_argument("--live", action="store_true", help="run on the camera")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--image", default=None, help="run on a saved raw camera image")
    args = parser.parse_args()
    if args.live or args.image:
        return run_live(load_config(), args.camera, args.image)
    return 0 if unittest.main(argv=[sys.argv[0]], exit=False).result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
