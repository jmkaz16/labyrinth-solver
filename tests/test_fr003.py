"""FR-003 Marble detection and tracking - verification tests.

System requirements and verification method:
    FR-3.001  Colour (HSV) detection plus shape or size filter          I / A   no test here (code review;
                                                                                detection rate in OR-001)
    FR-3.002  Marble centre in board coordinates                        T       TestFR3002Live (camera)
    FR-3.003  Tracking between frames with noise filtering              T       TestFR3003 (camera only)

FR-3.002 (simulation): the real maze (photo rectified, tests/test_fr002.real_texture) as the board
    plane, tilted in front of the fixed pinhole camera of tests/test_fr002.py (FR-2.004), with a
    3D marble: its centre is
    wall_height - diameter/2 below the homography plane (top of the walls), so the camera sees it
    shifted (parallax). The marble is put at known positions in the corridors, at every pose of
    FR-2.004 (level, pitch +-max, roll +-max). The image goes through the real pipeline
    (compute_homography -> warp_board -> ball_tracker.track_ball, parallax correction on) and the
    estimated centre is compared with the real one.
    Pass: mean error <= MEAN_POS_ERR_MM and max error <= MAX_POS_ERR_MM at every pose.
FR-3.003 (camera): marble at rest on the level board for N seconds. Standard deviation of the
    estimated position without filter (ball_tracker get_debug()["measured_px"]) and with filter
    (track_ball output). Pass: filtered std <= MAX_STATIC_STD_MM and not higher than without filter.
    Skipped unless --live.

FR-3.002 with the camera (--live, TestFR3002Live): platform level, real marble. N_TARGETS targets
    spread over the corridors are shown one by one (yellow ring = marble outline): put the marble
    inside the ring and press SPACE. Its estimated centre (track_ball, mean of 10 frames) is compared
    with the target. The error includes how well the marble is placed by hand.
    The simulation (TestFR3002, 3D marble and tilt) is kept as a class but not run by default.

Evidence: tests/output/fr003/ (see README.md there).

Run (from any folder):
    python tests/test_fr003.py -v --live                  # FR-3.002 and FR-3.003 with the camera
    python tests/test_fr003.py -v --live --camera 1 --seconds 20
"""
import argparse
import os
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
for p in (REPO / "solver", TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import test_fr002 as tfr2  # noqa: E402   (fixed camera and tilted board of FR-2.004)
from utils import load_config, open_camera  # noqa: E402
from vision import ball_tracker as bt  # noqa: E402
from vision import homography as hg  # noqa: E402

EVIDENCE_DIR = TESTS / "output" / "fr003"
MARBLE_HSV = (75, 180, 220)     # inside hsv_ranges.ball_green, like the real marble
POSITION_STEP_MM = 20.0         # FR-3.002: test positions at least a corridor width apart
FRAMES_PER_POSITION = 8         # FR-3.002: frames with the marble still before reading the estimate
MEAN_POS_ERR_MM = 1.0           # FR-3.002 proposal
MAX_POS_ERR_MM = 2.0            # FR-3.002 proposal: clearance per side, 16 mm marble in 20 mm corridor
LIVE_SECONDS = 10.0             # FR-3.003 default measuring time
WARMUP_FRAMES = 30
MAX_STATIC_STD_MM = 0.5         # FR-3.003 proposal: filtered position std, marble at rest


# --------------------------------------------------------------------------- helpers
def imwrite(path, img) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))


def header(img, text, ok) -> np.ndarray:
    head = np.full((36, img.shape[1], 3), (40, 150, 40) if ok else (40, 40, 200), np.uint8)
    cv2.putText(head, f"{'PASS' if ok else 'FAIL'}  {text}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([head, img])


def save_grid(name, tiles, cols, title, scale=0.6) -> Path:
    small = [cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in tiles]
    h, w = max(t.shape[0] for t in small), max(t.shape[1] for t in small)
    small = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in small]
    small += [np.full((h, w, 3), 255, np.uint8)] * (-len(small) % cols)
    rows = [np.hstack([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                       for t in small[i:i + cols]]) for i in range(0, len(small), cols)]
    grid = np.vstack(rows)
    lines = title.split("\n")
    head = np.full((14 + 30 * len(lines), grid.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(head, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE_DIR / f"{name}.png"
    imwrite(path, np.vstack([head, grid]))
    print(f"\n    evidence: {path} ", end="", file=sys.stderr, flush=True)
    return path


# =========================================================================== FR-3.002 (simulation)
def board_frame(cfg):
    """Canvas px <-> board mm (origin at the centre of the red maze square, x right, y down)."""
    ppm = tfr2.px_per_mm(cfg)
    (x0, y0), _, (x1, y1), _ = np.asarray(cfg["board"]["red_corner_dst_px"], float)
    return ppm, (x0 + x1) / 2, (y0 + y1) / 2


def to_image(cfg, pts_mm, pitch_deg, roll_deg) -> tuple[np.ndarray, np.ndarray]:
    """3D board points (mm, z up, z = 0 on the homography plane) -> camera px and depth (mm).
    Same camera and rotation as tests/test_fr002.tilted_view."""
    K = np.asarray(cfg["camera"]["camera_matrix"], float)
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    pivot = np.array([0.0, 0.0, -tfr2.PIVOT_BELOW_MM])
    P = (np.atleast_2d(pts_mm) - pivot) @ (Ry @ Rx).T + pivot
    depth = tfr2.CAMERA_HEIGHT_MM - P[:, 2]
    uv = np.column_stack([K[0, 0] * P[:, 0] / depth + K[0, 2], K[1, 1] * P[:, 1] / depth + K[1, 2]])
    return uv, depth


def with_marble(cfg, img, pos_px, pitch, roll) -> np.ndarray:
    """Draws the 3D marble at canvas position pos_px (its centre below the plane) in a camera image."""
    tc = bt._cfg(cfg)
    ppm, cu, cv_ = board_frame(cfg)
    r_mm = float(tc["ball_diameter_mm"]) / 2
    depth_below = float(tc["wall_height_mm"]) - r_mm
    centre = np.array([(pos_px[0] - cu) / ppm, (pos_px[1] - cv_) / ppm, -depth_below])
    uv, z = to_image(cfg, centre, pitch, roll)
    fx = float(np.asarray(cfg["camera"]["camera_matrix"], float)[0, 0])
    out = img.copy()
    bgr = cv2.cvtColor(np.uint8([[MARBLE_HSV]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    centre_i = (int(round(uv[0, 0] * 16)), int(round(uv[0, 1] * 16)))          # 4 bits sub-pixel
    cv2.circle(out, centre_i, int(round(fx * r_mm / z[0] * 16)), bgr, -1, cv2.LINE_AA, shift=4)
    return out


def marble_positions(cfg, texture) -> list[tuple[float, float]]:
    """Points spread over the corridors of the real maze where the whole marble is on the floor
    (farther than the marble radius + 3 px from every red wall), inside the maze square, at least
    POSITION_STEP_MM apart."""
    ppm, _, _ = board_frame(cfg)
    walls = (hg._red_mask(texture, cfg) > 0).astype(np.uint8)
    free = cv2.distanceTransform(1 - walls, cv2.DIST_L2, 5)
    (x0, y0), _, (x1, y1), _ = np.asarray(cfg["board"]["red_corner_dst_px"], float)
    r = float(cfg["board"]["ball_radius_px"])
    ys, xs = np.mgrid[int(y0) + 1:int(y1):3, int(x0) + 1:int(x1):3]
    ok = free[ys, xs] > r + 3
    cand = sorted(zip(xs[ok], ys[ok]), key=lambda p: -free[p[1], p[0]])   # corridor centres first
    out, step = [], POSITION_STEP_MM * ppm
    for x, y in cand:
        if all(np.hypot(x - a, y - b) >= step for a, b in out):
            out.append((float(x), float(y)))
    return sorted(out, key=lambda p: (p[1], p[0]))


def poses(cfg) -> dict:
    m = float(cfg["control"]["max_tilt_deg"])
    return {"level": (0.0, 0.0), "pitch +max": (m, 0.0), "pitch -max": (-m, 0.0),
            "roll +max": (0.0, m), "roll -max": (0.0, -m)}


def measure_positions(cfg) -> dict:
    """For every pose: H from the FR-2.004 tilt sequence (tracked frame by frame), then the marble at
    every test position, FRAMES_PER_POSITION frames through warp_board + track_ball."""
    canvas = tfr2.real_texture(cfg)
    positions = marble_positions(cfg, canvas)
    ppm = tfr2.px_per_mm(cfg)
    wanted = poses(cfg)
    hg.reset_homography()
    out = {}
    for i, (name, pitch, roll) in enumerate(tfr2.tilt_sequence(float(cfg["control"]["max_tilt_deg"]))):
        img = tfr2.tilted_view(cfg, canvas, pitch, roll, seed=i)
        H = hg.compute_homography(img, cfg)
        if name not in wanted:
            continue
        est, err, raw = [], [], []
        for k, p in enumerate(positions):
            frame = with_marble(cfg, img, p, pitch, roll)
            warped = hg.warp_board(frame, H, cfg)
            bt.reset_tracker()
            found, pos = False, (0.0, 0.0)
            for f in range(FRAMES_PER_POSITION):
                found, pos, _ = bt.track_ball(warped, None, cfg, t=f / 30.0)
            raw.append(bt.get_debug().get("raw_px"))
            est.append(pos if found else None)
            err.append(float(np.hypot(pos[0] - p[0], pos[1] - p[1]) / ppm) if found else float("inf"))
        e = np.array(err)
        fin = e[np.isfinite(e)]
        out[name] = {"pitch": pitch, "roll": roll, "warped": hg.warp_board(img, H, cfg), "positions": positions,
                     "est": est, "raw": raw, "err": err, "found": int(np.isfinite(e).sum()),
                     "mean": float(fin.mean()) if len(fin) else float("inf"), "max": float(e.max())}
    return out


def draw_positions(r) -> np.ndarray:
    """Green ring: real centre. Magenta dot: estimated centre. Line: error x10. Red X: not found."""
    img = r["warped"].copy()
    for p, q in zip(r["positions"], r["est"]):
        pi = (int(round(p[0])), int(round(p[1])))
        cv2.circle(img, pi, 9, (0, 170, 0), 2, cv2.LINE_AA)
        if q is None:
            cv2.drawMarker(img, pi, (0, 0, 220), cv2.MARKER_TILTED_CROSS, 18, 3)
            continue
        tip = (np.array(q) - p) * 10 + p
        cv2.line(img, pi, tuple(int(v) for v in tip), (255, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(round(v)) for v in q), 3, (255, 0, 255), -1, cv2.LINE_AA)
    return img


class TestFR3002(unittest.TestCase):
    """FR-3.002 Position estimation in simulation (not run by default: FR003_SIM=1 to run it)."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FR003_SIM") != "1":
            raise unittest.SkipTest("simulation not run by default (set FR003_SIM=1)")
        cls.cfg = load_config()
        cls.cfg["homography"]["corner_rotation"] = 0
        cls.cfg["tracker"]["parallax_correction"] = True
        cls.res = measure_positions(cls.cfg)
        n = len(next(iter(cls.res.values()))["positions"])
        print(f"\n\nFR-3.002 marble centre at {n} known positions, camera {tfr2.CAMERA_HEIGHT_MM:.0f} mm "
              f"(limits: mean {MEAN_POS_ERR_MM} mm, max {MAX_POS_ERR_MM} mm)")
        for name, r in cls.res.items():
            ok = r["mean"] <= MEAN_POS_ERR_MM and r["max"] <= MAX_POS_ERR_MM
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<11} found {r['found']}/{n}  "
                  f"mean {r['mean']:.2f} mm  max {r['max']:.2f} mm")
        save_grid("fr3002_position",
                  [header(draw_positions(r), f"{name}: mean {r['mean']:.2f}, max {r['max']:.2f} mm",
                          r["mean"] <= MEAN_POS_ERR_MM and r["max"] <= MAX_POS_ERR_MM)
                   for name, r in cls.res.items()], cols=3, scale=0.6,
                  title=f"FR-3.002 - marble centre in board coordinates (limits: mean {MEAN_POS_ERR_MM} mm, "
                        f"max {MAX_POS_ERR_MM} mm)\ngreen ring: real centre, magenta: estimated, line: error x10")

    def test_marble_found_everywhere(self):
        for name, r in self.res.items():
            with self.subTest(pose=name):
                self.assertEqual(r["found"], len(r["positions"]))

    def test_centre_error(self):
        for name, r in self.res.items():
            with self.subTest(pose=name):
                self.assertLessEqual(r["mean"], MEAN_POS_ERR_MM, f"mean {r['mean']:.2f} mm")
                self.assertLessEqual(r["max"], MAX_POS_ERR_MM, f"max {r['max']:.2f} mm")


# =========================================================================== FR-3.003 (camera)
def record_static(cfg, camera_id=None, seconds=LIVE_SECONDS, cap=None) -> dict:
    """Marble at rest: estimated position without filter (measured_px) and with filter (track_ball)
    on every frame, through the real pipeline (apply_calibration -> compute_homography -> warp)."""
    own = cap is None
    cap = open_camera(cfg, camera_id) if own else cap
    hg.reset_homography()
    bt.reset_tracker()
    valid = bt.default_valid_mask(cfg)
    raw, filt, lost, last = [], [], 0, None
    try:
        for _ in range(WARMUP_FRAMES):
            ok, frame = cap.read()
            if ok:
                frame = hg.apply_calibration(frame, cfg)
                bt.track_ball(hg.warp_board(frame, hg.compute_homography(frame, cfg), cfg), valid, cfg,
                              t=time.perf_counter())
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            if not ok:
                lost += 1
                continue
            frame = hg.apply_calibration(frame, cfg)
            last = hg.warp_board(frame, hg.compute_homography(frame, cfg), cfg)
            found, pos, _ = bt.track_ball(last, valid, cfg, t=time.perf_counter())
            m = bt.get_debug().get("measured_px")
            if not found or m is None:
                lost += 1
                continue
            raw.append(m)
            filt.append(pos)
    finally:
        if own:
            cap.release()
    ppm = tfr2.px_per_mm(cfg)
    raw_mm, filt_mm = np.asarray(raw, float) / ppm, np.asarray(filt, float) / ppm
    std = lambda a: float(np.sqrt(a.var(axis=0).sum())) if len(a) > 1 else float("inf")   # radial std
    return {"raw": raw_mm, "filt": filt_mm, "std_raw": std(raw_mm), "std_filt": std(filt_mm),
            "frames": len(raw), "lost": lost, "warped": last}


def draw_static(res) -> np.ndarray:
    """Left: last rectified frame. Right: positions around their mean (mm), grey = without filter,
    blue = with filter; circle = MAX_STATIC_STD_MM."""
    left = res["warped"].copy() if res["warped"] is not None else np.zeros((661, 640, 3), np.uint8)
    size, span = left.shape[0], 2.0                                       # plot +-2 mm
    plot = np.full((size, size, 3), 255, np.uint8)
    c = size // 2
    s = (size / 2 - 30) / span
    cv2.line(plot, (c, 20), (c, size - 20), (220, 220, 220), 1)
    cv2.line(plot, (20, c), (size - 20, c), (220, 220, 220), 1)
    cv2.circle(plot, (c, c), int(MAX_STATIC_STD_MM * s), (0, 0, 220), 1, cv2.LINE_AA)
    if len(res["raw"]):
        mean = res["filt"].mean(axis=0)
        for arr, col in ((res["raw"], (160, 160, 160)), (res["filt"], (200, 90, 0))):
            for x, y in (arr - mean):
                cv2.circle(plot, (int(c + x * s), int(c + y * s)), 2, col, -1, cv2.LINE_AA)
    cv2.putText(plot, f"std without filter {res['std_raw']:.3f} mm   with filter {res['std_filt']:.3f} mm",
                (20, size - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    ok = res["std_filt"] <= MAX_STATIC_STD_MM and res["std_filt"] <= res["std_raw"]
    return np.hstack([header(left, f"{res['frames']} frames, marble lost {res['lost']}", res["lost"] == 0),
                      header(plot, f"filtered std {res['std_filt']:.3f} mm", ok)])


class TestFR3003(unittest.TestCase):
    """FR-3.003 Tracking and filtering: a stable position estimate of the marble between frames."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FR003_LIVE") != "1":
            raise unittest.SkipTest("camera test: run with --live")
        cfg = load_config()
        cam = os.environ.get("FR003_CAMERA")
        seconds = float(os.environ.get("FR003_SECONDS", LIVE_SECONDS))
        print("\n\nFR-3.003: platform level, marble AT REST in a corridor, no hands. Starting in 5 s...")
        time.sleep(5)
        cls.res = record_static(cfg, None if cam in (None, "") else int(cam), seconds)
        r = cls.res
        print(f"FR-3.003: {r['frames']} frames, lost {r['lost']}, std without filter {r['std_raw']:.3f} mm, "
              f"with filter {r['std_filt']:.3f} mm (limit {MAX_STATIC_STD_MM} mm)")
        save_grid("fr3003_static", [draw_static(r)], cols=1, scale=0.8,
                  title="FR-3.003 - marble at rest: estimated position with and without filter\n"
                        "grey: without filter, blue: with filter (around the mean), red circle: limit")

    def test_marble_tracked(self):
        self.assertGreater(self.res["frames"], 0, "marble never found")

    def test_filtered_position_is_stable(self):
        self.assertLessEqual(self.res["std_filt"], MAX_STATIC_STD_MM)

    def test_filter_reduces_noise(self):
        self.assertLessEqual(self.res["std_filt"], self.res["std_raw"])


# =========================================================================== FR-3.002 (camera)
N_TARGETS = 9
WINDOW = "FR-3.002 live"


def wait_space(cam, text, target=None, r=None) -> str:
    """Live rectified board with the target ring until SPACE / s / q."""
    while True:
        canvas = cam.canvas()
        img = canvas.copy() if canvas is not None else np.zeros((661, 640, 3), np.uint8)
        if target is not None:
            cv2.circle(img, tuple(int(v) for v in target), int(r), (0, 220, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(img, tuple(int(v) for v in target), (0, 220, 255), cv2.MARKER_CROSS, 12, 1)
        for i, line in enumerate((text, "SPACE ok   s skip   q quit")):
            cv2.putText(img, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(" "), ord("s"), ord("q")):
            return chr(key)


class TestFR3002Live(unittest.TestCase):
    """FR-3.002 with the camera: estimated centre of the real marble vs on-screen targets."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FR003_LIVE") != "1":
            raise unittest.SkipTest("camera test: run with --live")
        import main as game_main
        cfg = load_config()
        cam_id = os.environ.get("FR003_CAMERA", "")
        cam = game_main.Camera(cfg, int(cam_id) if cam_id else None)
        r_px = float(cfg["board"]["ball_radius_px"])
        ppm = tfr2.px_per_mm(cfg)
        positions, est = [], []
        try:
            hg.reset_homography()
            if wait_space(cam, "Empty board, platform level: SPACE") == "q":
                raise unittest.SkipTest("cancelled")
            board = cam.empty_board(10)
            cand = marble_positions(cfg, board)
            targets = [cand[i] for i in np.linspace(0, len(cand) - 1, min(N_TARGETS, len(cand))).astype(int)]
            for k, p in enumerate(targets):
                key = wait_space(cam, f"Marble inside the ring ({k + 1}/{len(targets)})", p, r_px)
                if key == "q":
                    break
                if key == "s":
                    continue
                bt.reset_tracker()
                got = []
                for f in range(20):
                    c = cam.canvas()
                    if c is None:
                        continue
                    found, pos, _ = bt.track_ball(c, None, cfg)
                    if found and f >= 10:
                        got.append(pos)
                positions.append(p)
                est.append(tuple(np.mean(got, axis=0)) if got else None)
                e = "not found" if not got else f"{np.hypot(*(np.subtract(est[-1], p))) / ppm:.2f} mm"
                print(f"  target {k + 1}: {e}")
        finally:
            cam.release()
            cv2.destroyAllWindows()
        if not positions:
            raise unittest.SkipTest("no targets measured")
        err = np.array([np.hypot(*(np.subtract(q, p))) / ppm if q else np.inf for p, q in zip(positions, est)])
        fin = err[np.isfinite(err)]
        cls.res = {"warped": board, "positions": positions, "est": est, "err": err,
                   "found": len(fin), "mean": float(fin.mean()) if len(fin) else np.inf, "max": float(err.max())}
        r = cls.res
        ok = r["mean"] <= MEAN_POS_ERR_MM and r["max"] <= MAX_POS_ERR_MM
        print(f"FR-3.002 live: {r['found']}/{len(positions)} found, mean {r['mean']:.2f} mm, max {r['max']:.2f} mm "
              f"(limits {MEAN_POS_ERR_MM} / {MAX_POS_ERR_MM} mm)")
        save_grid("fr3002_position_live", [header(draw_positions(r), f"camera: mean {r['mean']:.2f}, max {r['max']:.2f} mm", ok)],
                  cols=1, scale=0.8, title="FR-3.002 live - real marble on the targets\n"
                                           "green ring: target, magenta: estimated centre, line: error x10")

    def test_marble_found(self):
        self.assertEqual(self.res["found"], len(self.res["positions"]))

    def test_centre_error(self):
        self.assertLessEqual(self.res["mean"], MEAN_POS_ERR_MM, f"mean {self.res['mean']:.2f} mm")
        self.assertLessEqual(self.res["max"], MAX_POS_ERR_MM, f"max {self.res['max']:.2f} mm")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--live", action="store_true", help="also run FR-3.003 with the camera")
    ap.add_argument("--camera", default="", help="camera id (default: settings.yaml)")
    ap.add_argument("--seconds", default=str(LIVE_SECONDS), help="FR-3.003 measuring time")
    args, rest = ap.parse_known_args()
    os.environ.update(FR003_LIVE="1" if args.live else "0", FR003_CAMERA=args.camera, FR003_SECONDS=args.seconds)
    unittest.main(argv=[sys.argv[0]] + rest)
