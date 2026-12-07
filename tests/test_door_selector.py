"""Tests for solver/vision/door_selector.py (choose entrance/exit by pointing with a finger).

From the repository root:

  Unit tests on synthetic images (no camera):
      python -m unittest tests.test_door_selector -v

  Live test with the camera (platform level, board placed, no marble):
      python tests/test_door_selector.py --live            # entrance, exit, new entrance
      python tests/test_door_selector.py --live --doors 2  # entrance, exit
  Keep the hands away for a moment (reference), then point at a door and keep the finger there
  ~1 s; take the hand away and point at the next one. Keys: r start again, m hand mask, q quit.
  When done it shows the maze path ENTRANCE -> EXIT (green) and, with 3 doors, the return path
  EXIT -> NEW ENTRANCE (magenta) on the return lane. Any key closes it.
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

from tests.test_homography import make_canvas  # noqa: E402
from utils import load_config, open_camera  # noqa: E402
from vision import door_selector as ds  # noqa: E402
from vision import homography as hg  # noqa: E402

SKIN = (150, 180, 225)          # BGR, light skin
TIP_TOL_PX = 8.0
FPS = 10.0
REAL_CAPTURE = REPO / "experiments" / "board_raw_20261207_131859.png"


# --------------------------------------------------------------------------- synthetic hand
def noisy(img: np.ndarray, seed: int, sigma: float = 3.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def entry_point(shape, side: str) -> np.ndarray:
    h, w = shape[:2]
    return np.float32({"bottom": (w * 0.45, h - 1), "top": (w * 0.6, 0),
                       "left": (0, h * 0.55), "right": (w - 1, h * 0.4)}[side])


def with_hand(img: np.ndarray, tip, side: str = "bottom", seed: int = 1) -> np.ndarray:
    """Draws an arm coming from the `side` border with a pointing finger ending at `tip`."""
    out = img.copy()
    tip = np.float32(tip)
    start = entry_point(img.shape, side)
    v = tip - start
    u = v / np.linalg.norm(v)
    n = np.float32([-u[1], u[0]])
    knuckle = tip - 70 * u
    arm = [start + 45 * n, knuckle + 40 * n, knuckle - 40 * n, start - 45 * n]
    finger = [knuckle + 11 * n, tip + 6 * n, tip - 6 * n, knuckle - 11 * n]
    for poly in (arm, finger):
        cv2.fillConvexPoly(out, np.round(poly).astype(np.int32), SKIN)
    return noisy(out, seed, 2.0)


def with_shadow(img: np.ndarray, factor: float = 0.6, blue: float = 1.0) -> np.ndarray:
    """Soft shadow of an arm and a hand coming from the bottom border. blue > 1: the shadow is
    lit by bluish ambient light (B x factor*blue, G x factor, R x factor/blue)."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (240, h), (90, 260), 0, 0, 360, 1, -1)
    cv2.ellipse(m, (250, 380), (40, 60), 0, 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (31, 31), 0)[..., None]
    k = np.float32([factor * blue, factor, factor / blue])
    return np.clip(img * (1 - m) + img * k * m, 0, 255).astype(np.uint8)


class DoorSelectorTestCase(unittest.TestCase):

    def setUp(self):
        self.cfg = load_config()
        self.canvas = make_canvas(self.cfg)
        self.reference = noisy(self.canvas, 0)
        self.doors = ds.door_positions(self.reference, self.cfg)
        self.empty = lambda seed=5: noisy(self.canvas, seed)
        self.t = 0.0

    def feed(self, sel: ds.DoorSelector, frame_fn, seconds: float) -> list[dict]:
        """Feeds frames at FPS for `seconds`; frame_fn(k) gives the k-th frame."""
        out = []
        for k in range(int(round(seconds * FPS))):
            out.append(sel.update(frame_fn(k), self.t))
            self.t += 1.0 / FPS
        return out

    def point(self, sel, door_or_px, seconds=1.4, side="bottom"):
        tip = self.doors[door_or_px] if isinstance(door_or_px, int) else door_or_px
        return self.feed(sel, lambda k: with_hand(self.canvas, tip, side, seed=10 + k), seconds)

    def away(self, sel, seconds=0.4):
        return self.feed(sel, lambda k: self.empty(30 + k), seconds)


# --------------------------------------------------------------------------- doors
class TestDoors(DoorSelectorTestCase):

    def test_four_doors_three_front_one_back(self):
        self.assertEqual(len(self.doors), 4)
        b = self.cfg["board"]
        (x0, y0), _, (x1, y1), _ = b["red_corner_dst_px"]
        xm = (x0 + x1) / 2
        expected = [(x0 + 70, y0), (xm, y0), (x1 - 70, y0), (xm, y1)]   # gaps drawn by make_canvas
        for d, e in zip(self.doors, expected):
            self.assertLess(np.hypot(d[0] - e[0], d[1] - e[1]), 12, (d, e))

    def test_extra_gap_is_not_a_door(self):
        canvas = self.canvas.copy()
        x0, y0 = (int(round(v)) for v in self.cfg["board"]["red_corner_dst_px"][0])
        canvas[300:360, x0:x0 + 15] = canvas[200, 40]      # a gap in the left side (glare, ...)
        doors = ds.door_positions(noisy(canvas, 0), self.cfg)
        self.assertEqual(len(doors), 4)
        self.assertTrue(all(abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 2 for a, b in zip(doors, self.doors)))

    def test_no_gap_detected_uses_config_positions(self):
        self.cfg["doors"] = dict(self.cfg.get("doors", {}), match_px=0)
        doors = ds.door_positions(self.reference, self.cfg)
        self.assertEqual(doors, [tuple(p) for p in self.cfg["doors"]["positions_px"]])


# --------------------------------------------------------------------------- hand and fingertip
class TestFingertip(DoorSelectorTestCase):

    def tip_of(self, frame):
        return ds.find_fingertip(ds.hand_mask(frame, self.reference, self.cfg), self.cfg)

    def test_fingertip_from_every_side(self):
        cases = [((200, 300), "bottom"), ((350, 120), "left"), ((450, 450), "top"),
                 ((250, 500), "right"), (self.doors[3], "bottom"), (self.doors[0], "left")]
        for tip, side in cases:
            with self.subTest(tip=tip, side=side):
                found = self.tip_of(with_hand(self.canvas, tip, side))
                self.assertIsNotNone(found)
                self.assertLess(np.hypot(found[0] - tip[0], found[1] - tip[1]), TIP_TOL_PX, found)

    def test_empty_board_has_no_hand(self):
        self.assertIsNone(self.tip_of(self.empty()))

    def test_shadow_is_not_a_hand(self):
        self.assertIsNone(self.tip_of(noisy(with_shadow(self.canvas), 3)))

    def test_small_blob_away_from_the_border_is_not_a_hand(self):
        img = self.empty()
        cv2.circle(img, (300, 300), 30, SKIN, -1)              # an object on the board
        self.assertIsNone(self.tip_of(img))


# --------------------------------------------------------------------------- selection
class TestSelection(DoorSelectorTestCase):

    def test_entrance_then_exit(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 1)
        self.assertEqual(sel.chosen, [1])
        self.away(sel)
        self.point(sel, 3)
        self.assertEqual(sel.chosen, [1, 3])
        self.assertTrue(sel.done)
        self.assertEqual(sel.chosen_px, [self.doors[1], self.doors[3]])
        self.assertEqual(sel.chosen_labels, ["b", "d"])

    def test_dwell_time_is_needed(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        states = self.point(sel, 2, seconds=1.4)
        first = next(k for k, s in enumerate(states) if s["new"] is not None)
        self.assertAlmostEqual(first / FPS, self.cfg["doors"]["dwell_s"], delta=0.15)
        self.assertGreater(states[first - 1]["progress"], 0.7)

    def test_short_pass_over_a_door_is_ignored(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 0, seconds=0.5)
        self.away(sel)
        self.point(sel, 1, seconds=0.5)
        self.assertEqual(sel.chosen, [])

    def test_points_that_are_not_doors_are_never_chosen(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        d = self.doors[1]
        for p in [(350, 330), (200, 450), (d[0] + 80, d[1]), (d[0], d[1] + 90), (40, 40)]:
            self.point(sel, p, seconds=2.0)
            self.away(sel)
        self.assertEqual(sel.chosen, [])

    def test_near_a_door_snaps_to_it(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        d = self.doors[2]
        self.point(sel, (d[0] + 20, d[1] + 25))
        self.assertEqual(sel.chosen, [2])

    def test_exit_cannot_be_the_entrance(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 0)
        self.away(sel)
        states = self.point(sel, 0, seconds=2.0)
        self.assertEqual(sel.chosen, [0])
        self.assertIn("already chosen", states[-1]["message"])

    def test_hand_must_leave_before_the_next_door(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 0)
        states = self.point(sel, 3, seconds=2.0)          # straight to the next door
        self.assertEqual(sel.chosen, [0])
        self.assertTrue(states[-1]["waiting_clear"])
        self.away(sel)
        self.point(sel, 3)
        self.assertEqual(sel.chosen, [0, 3])

    def test_three_doors_for_the_return(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=3, doors=self.doors)
        for door in (0, 3, 2):
            self.point(sel, door)
            self.away(sel)
        self.assertEqual(sel.chosen, [0, 3, 2])
        self.assertTrue(sel.done)

    def test_new_entrance_can_be_the_first_entrance(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=3, doors=self.doors)
        for door in (1, 3, 1):
            self.point(sel, door)
            self.away(sel)
        self.assertEqual(sel.chosen, [1, 3, 1])

    def test_nothing_more_is_chosen_when_done(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        for door in (0, 3, 1):
            self.point(sel, door)
            self.away(sel)
        self.assertEqual(sel.chosen, [0, 3])

    def test_result_for_the_astar(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=3, doors=self.doors)
        for door in (0, 3, 2):
            self.point(sel, door)
            self.away(sel)
        res = sel.result()
        self.assertEqual(res.labels, ["a", "d", "c"])
        self.assertEqual(res.maze_leg(), (self.doors[0], self.doors[3]))
        self.assertEqual(res.return_leg(), (self.doors[3], self.doors[2]))
        self.assertEqual(res.new_entrance_px, self.doors[2])
        self.assertEqual(list(res.doors_px), ["a", "b", "c", "d"])

    def test_result_without_new_entrance(self):
        res = ds.DoorSelection(["b", "d"], dict(zip(ds.DOOR_LABELS, self.doors)))
        self.assertEqual(res.maze_leg(), (self.doors[1], self.doors[3]))
        self.assertIsNone(res.new_entrance_px)
        with self.assertRaises(ValueError):
            res.return_leg()

    def test_draw_selection_runs(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 1, seconds=0.5)
        self.assertEqual(ds.draw_selection(self.canvas, sel).shape, self.canvas.shape)


@unittest.skipUnless(REAL_CAPTURE.exists(), f"needs {REAL_CAPTURE.name}")
class TestRealCapture(DoorSelectorTestCase):
    """Synthetic hand drawn on a real rectified photo of the board."""

    def setUp(self):
        super().setUp()
        hg.reset_homography()
        frame = hg.apply_calibration(cv2.imread(str(REAL_CAPTURE)), self.cfg)
        self.canvas = hg.warp_board(frame, hg.compute_homography(frame, self.cfg), self.cfg)
        self.reference = noisy(self.canvas, 0)
        self.doors = ds.door_positions(self.reference, self.cfg)

    def test_real_doors_are_the_config_doors(self):
        for d, p in zip(self.doors, self.cfg["doors"]["positions_px"]):
            self.assertLess(np.hypot(d[0] - p[0], d[1] - p[1]), self.cfg["doors"]["match_px"] + 1)

    def test_choose_on_the_real_board(self):
        sel = ds.DoorSelector(self.reference, self.cfg, n=2, doors=self.doors)
        self.point(sel, 2, side="right")
        self.away(sel)
        self.point(sel, 3, side="bottom")
        self.assertEqual(sel.chosen, [2, 3])

    def test_shadows_on_the_real_board_are_not_a_hand(self):
        for factor in (0.85, 0.6, 0.4, 0.3):
            for blue in (1.0, 1.15, 1.3):
                with self.subTest(factor=factor, blue=blue):
                    img = noisy(with_shadow(self.canvas, factor, blue), 3)
                    mask = ds.hand_mask(img, self.reference, self.cfg)
                    self.assertIsNone(ds.find_fingertip(mask, self.cfg))

    def test_light_and_dark_skin_with_its_shadow(self):
        global SKIN
        old = SKIN
        try:
            for skin in [(150, 180, 225), (170, 190, 215), (110, 140, 190), (80, 110, 160), (60, 80, 120)]:
                SKIN = skin
                for door in (0, 1, 3):
                    with self.subTest(skin=skin, door=door):
                        tip = self.doors[door]
                        img = with_hand(with_shadow(self.canvas, 0.5, 1.2), tip, "bottom" if door < 3 else "left")
                        found = ds.find_fingertip(ds.hand_mask(img, self.reference, self.cfg), self.cfg)
                        self.assertIsNotNone(found)
                        self.assertLess(np.hypot(found[0] - tip[0], found[1] - tip[1]), 10, found)
        finally:
            SKIN = old


# --------------------------------------------------------------------------- live
def draw_paths(sel: ds.DoorSelection, cfg: dict) -> np.ndarray:
    """Maze path entrance -> exit (green) and return path exit -> new entrance (magenta)."""
    from planning import astar
    from vision import map_builder as mb
    img = sel.reference.copy()
    grid, _ = mb.build_occupancy_grid(sel.reference, cfg)
    legs = [("maze", grid, *sel.maze_leg(), (0, 200, 0))]
    if sel.new_entrance_px is not None:
        legs.append(("return", mb.build_return_grid(sel.reference, cfg), *sel.return_leg(), (255, 0, 255)))
    y = 22
    for name, g, a, b, colour in legs:
        path = astar.plan_path(g, a, b)
        if len(path) > 1:
            cv2.polylines(img, [np.int32(path)], False, colour, 3)
        text = f"{name} {a} -> {b}: " + (f"{len(path)} waypoints" if path else "NO PATH")
        print(text)
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        y += 24
    for k, label in enumerate(sel.labels):
        p = sel.doors_px[label]
        cv2.putText(img, f"{ds.NAMES[k]} ({label})", (p[0] - 55, p[1] + (-50 if p[1] > 330 else 60)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    return img


def run_live(cfg: dict, camera_id, n: int) -> int:
    cap = open_camera(cfg, camera_id)
    try:
        res = ds.run_door_selection(cap, cfg, n=n)
    finally:
        cap.release()
    if res is None:
        print("Door selection cancelled")
        return 1
    for name, label in zip(ds.NAMES, res.labels):
        print(f"{name}: door {label} {res.doors_px[label]}")
    cv2.imshow("paths", draw_paths(res, cfg))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Door selector: unit tests or live check.")
    parser.add_argument("--live", action="store_true", help="run on the camera")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--doors", type=int, default=3, help="doors to choose in the live test")
    args = parser.parse_args()
    if args.live:
        return run_live(load_config(), args.camera, args.doors)
    return 0 if unittest.main(argv=[sys.argv[0]], exit=False).result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
