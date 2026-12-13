"""FR-002 Labyrinth perception - verification tests.

System requirements and verification method:
    FR-2.001  Colour image of the whole board, fixed camera, 30 fps    I + T   TestFR2001 (camera only)
    FR-2.002  Image -> board calibration                                T       TestFR2002 (simulation)
    FR-2.003  Discrete grid that tells corridors from walls             T       TestFR2003 (simulation)
    FR-2.004  Mapping valid over the whole tilt range (fixed camera)    T       TestFR2004 (simulation)

FR-2.001 (camera): N seconds of frames from utils.open_camera with a timestamp per frame.
    Pass: measured fps >= MIN_FPS, every frame is a 1280x720 colour image, and the 4 red maze
    corners are found inside the image (whole board in view). Skipped unless --live.
Simulation board: the real maze. REAL_BOARD (photo of the empty board) is rectified once and used as
the texture of the board plane in the camera scenes ("real texture" below).

FR-2.002 (simulation, real texture seen by the cameras of tests/test_homography.py, known transform):
    known board points (a 20 mm grid over the red maze square) are projected into the camera image
    with the true transform and back to the board with the H of homography.compute_homography.
    Pass: max reprojection error <= MAX_REPROJ_MM in every scene.
FR-2.003 (simulation, code of tests/test_map_builder.py):
    real texture seen by the level camera of FR-2.004 -> compute_homography -> warp -> map_builder:
    every red wall pixel of the texture falls on an obstacle cell and the centre line of every
    corridor (medial axis of the floor, farther than 45 % of CORRIDOR_MM from the walls) is free;
    the 3 real photos: map_builder checks 4-8 of test_map_builder.
FR-2.004 (simulation): the real texture is tilted in 3D in front of
    a fixed pinhole camera (camera.camera_matrix, CAMERA_HEIGHT_MM above the board). The platform goes
    level -> pitch +max -> level -> pitch -max -> roll +max -> roll -max (control.max_tilt_deg), one
    frame every TILT_STEP_DEG, with compute_homography on every frame (tracking, as in main.py).
    At each pose, control points on the homography plane (corners and tips of the red walls of the
    real maze, not the 4 outer corners) are MEASURED on the rectified image (sub-pixel template
    matching of a patch of the texture) and compared with their real position (where they are in the
    texture). Pass: max error <= MAX_TILT_ERR_MM at every pose.

Evidence: tests/output/fr002/ (see README.md there).

Run (from any folder):
    python tests/test_fr002.py -v                         # FR-2.002, FR-2.003 (FR-2.001 skipped)
    python tests/test_fr002.py -v --live                  # also FR-2.001 with the camera
    python tests/test_fr002.py -v --live --camera 1 --seconds 20
    python tests/test_fr002.py -v TestFR2004Live --live --port COM5 --tilt 5
Camera versions (--live): TestFR2001; TestFR2003Live (empty board seen by the camera, checks 4-8 of
    test_map_builder); TestFR2004Live (Arduino + platform, NO marble: the platform is tilted to
    +-tilt on each axis and the control points are compared with their level position).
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

import main as game_main  # noqa: E402     (Camera, serial bridge)
import test_homography as th  # noqa: E402   (calibration test: synthetic scenes)
import test_map_builder as tmb  # noqa: E402  (map_builder test: synthetic board and checks)
from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402

EVIDENCE_DIR = TESTS / "output" / "fr002"
PHOTOS = [REPO / "experiments" / f"board_raw_20261207_{t}.png" for t in ("131859", "131903", "142321")]
REAL_BOARD = REPO / "experiments" / "board_raw_20261207_142321.png"   # texture of the simulated board

MIN_FPS = 30.0             # FR-2.001
LIVE_SECONDS = 10.0        # FR-2.001 default measuring time (after WARMUP_FRAMES)
WARMUP_FRAMES = 30
CORNER_MARGIN_PX = 5       # FR-2.001: red corners at least this far from the image border
MAX_REPROJ_MM = 1.0        # FR-2.002 proposal: max error on known board points
GRID_STEP_MM = 20.0        # FR-2.002: known points every corridor width
CORRIDOR_MM = 20.0         # FR-2.003: corridor width (DC-003)
CAMERA_HEIGHT_MM = 240.0   # FR-2.004: camera above the board (docs/architecture.md, fixed tripod)
PIVOT_BELOW_MM = 0.0       # FR-2.004: platform rotation centre below the board centre
TILT_STEP_DEG = 1.0        # FR-2.004: tilt change between two frames
MAX_TILT_ERR_MM = 1.0      # FR-2.004 proposal: max error of the control points at any tilt
P95_TILT_ERR_MM = 2.0      # FR-2.004: 95th percentile of tilt errors
MIN_FOUND = 0.9            # FR-2.004: share of control points that must be found
N_CONTROL_POINTS = 30      # FR-2.004: control points (strongest red-wall corners)
PATCH_PX = 12              # FR-2.004: half size of the template around a control point
SEARCH_PX = 20             # FR-2.004: search margin around the expected position


# --------------------------------------------------------------------------- helpers
def imread(path) -> np.ndarray | None:
    data = np.fromfile(str(path), np.uint8) if Path(path).exists() else np.empty(0, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))


def px_per_mm(cfg) -> float:
    b = cfg["board"]
    return float(np.ptp(np.asarray(b["aruco_dst_pts"], float)[:, 0]) / float(b["width_mm"]))


_TEXTURE = {}


def real_texture(cfg) -> np.ndarray:
    """REAL_BOARD rectified with the current homography: the board plane of every simulated scene.
    Raises unittest.SkipTest if the photo is missing."""
    if "img" not in _TEXTURE:
        frame = imread(REAL_BOARD)
        if frame is None:
            raise unittest.SkipTest(f"needs {REAL_BOARD.name} in experiments/")
        hg.reset_homography()
        frame = hg.apply_calibration(frame, cfg)
        _TEXTURE["img"] = hg.warp_board(frame, hg.compute_homography(frame, cfg), cfg)
        hg.reset_homography()
    return _TEXTURE["img"].copy()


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


# =========================================================================== FR-2.001 (camera)
def measure_camera(cfg, camera_id=None, seconds=LIVE_SECONDS) -> dict:
    """Grabs frames for `seconds` and returns fps, frame checks and one frame with the corners."""
    cap = open_camera(cfg, camera_id)
    try:
        for _ in range(WARMUP_FRAMES):
            cap.read()
        stamps, bad, last = [], [], None
        t_end = time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            t = time.perf_counter()
            if not ok or frame is None:
                bad.append("read failed")
                continue
            stamps.append(t)
            if frame.ndim != 3 or frame.shape[:2] != (720, 1280):
                bad.append(f"shape {frame.shape}")
            elif np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 1], frame[..., 2]):
                bad.append("grey frame")
            last = frame
    finally:
        cap.release()
    dt = np.diff(stamps)
    fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    corners, inside = None, False
    if last is not None:
        frame = hg.apply_calibration(last, cfg)
        hg.reset_homography()
        try:
            hg.compute_homography(frame, cfg)
            corners = hg.get_last_corners()
            h, w = frame.shape[:2]
            m = CORNER_MARGIN_PX
            inside = bool(((corners[:, 0] >= m) & (corners[:, 0] <= w - 1 - m) &
                           (corners[:, 1] >= m) & (corners[:, 1] <= h - 1 - m)).all())
        except RuntimeError:
            pass
        last = frame
    return {"fps": fps, "frames": len(stamps), "dt": dt, "bad": bad, "frame": last,
            "corners": corners, "inside": inside}


def draw_camera(res) -> np.ndarray:
    """Left: last frame with the red corners. Right: instantaneous fps of every frame."""
    frame = res["frame"].copy() if res["frame"] is not None else np.zeros((720, 1280, 3), np.uint8)
    if res["corners"] is not None:
        cv2.polylines(frame, [res["corners"].astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
        for p in res["corners"]:
            cv2.circle(frame, tuple(int(v) for v in p), 10, (0, 255, 0), -1, cv2.LINE_AA)
    left = header(frame, f"whole board in view: {res['inside']}", res["inside"])
    plot = np.full((left.shape[0] - 36, 900, 3), 255, np.uint8)       # + 36 px header = left height
    x0, y0, x1, y1 = 60, 60, 880, plot.shape[0] - 40
    f_max = 60.0
    yv = lambda f: int(y1 - (min(f, f_max) / f_max) * (y1 - y0))
    cv2.rectangle(plot, (x0, y0), (x1, y1), (0, 0, 0), 1)
    for f in (0, 15, 30, 45, 60):
        cv2.line(plot, (x0, yv(f)), (x1, yv(f)), (220, 220, 220), 1)
        cv2.putText(plot, str(f), (20, yv(f) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.line(plot, (x0, yv(MIN_FPS)), (x1, yv(MIN_FPS)), (0, 0, 220), 2)
    inst = 1.0 / np.maximum(res["dt"], 1e-6) if len(res["dt"]) else np.zeros(0)
    if len(inst) > 1:
        xs = np.linspace(x0, x1, len(inst)).astype(int)
        cv2.polylines(plot, [np.int32(np.column_stack([xs, [yv(f) for f in inst]]))], False, (200, 90, 0), 1, cv2.LINE_AA)
    ok = res["fps"] >= MIN_FPS
    cv2.putText(plot, f"mean {res['fps']:.2f} fps over {res['frames']} frames (red: {MIN_FPS:.0f} fps)",
                (x0, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    right = header(plot, f"{res['fps']:.2f} fps", ok)
    return np.hstack([left, right])


class TestFR2001(unittest.TestCase):
    """FR-2.001 Image acquisition: colour images of the whole board from the fixed camera at 30 fps."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FR002_LIVE") != "1":
            raise unittest.SkipTest("camera test: run with --live")
        cam = os.environ.get("FR002_CAMERA")
        cls.res = measure_camera(load_config(), None if cam in (None, "") else int(cam),
                                 float(os.environ.get("FR002_SECONDS", LIVE_SECONDS)))
        r = cls.res
        print(f"\n\nFR-2.001: {r['fps']:.2f} fps over {r['frames']} frames, bad frames {len(r['bad'])}, "
              f"whole board in view {r['inside']}")
        save_grid("fr2001_camera", [draw_camera(r)], cols=1, scale=0.6,
                  title="FR-2.001 - camera frame rate and whole board in view\n"
                        "left: last frame, green = red maze corners; right: fps of every frame")

    def test_frame_rate(self):
        self.assertGreaterEqual(self.res["fps"], MIN_FPS)

    def test_colour_frames_of_the_right_size(self):
        self.assertEqual(self.res["bad"], [])

    def test_whole_board_in_view(self):
        self.assertIsNotNone(self.res["corners"], "red maze corners not found")
        self.assertTrue(self.res["inside"], "a maze corner is at the image border")


# =========================================================================== FR-2.002 (simulation)
def known_points(cfg) -> np.ndarray:
    """Known board points (canvas px): a GRID_STEP_MM grid over the red maze square, corners included."""
    (x0, y0), _, (x1, y1), _ = np.asarray(cfg["board"]["red_corner_dst_px"], float)
    step = GRID_STEP_MM * px_per_mm(cfg)
    xs = np.r_[np.arange(x0, x1, step), x1]
    ys = np.r_[np.arange(y0, y1, step), y1]
    return np.float32([(x, y) for y in ys for x in xs])


def scenes() -> dict:
    """Camera views of tests/test_homography.py: name -> quad where the canvas corners land."""
    c = th.BASE_QUAD.mean(axis=0)
    a = np.radians(35)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tilt = th.BASE_QUAD + np.float32([[12, 0], [10, -8], [-12, 0], [-10, 8]])
    return {"base view": th.BASE_QUAD,
            "camera turned 90 deg": np.roll(th.BASE_QUAD, -1, axis=0),
            "board turned 35 deg": np.float32((th.BASE_QUAD - c) @ rot.T + c),
            "platform tilted": tilt,
            "board shifted": th.BASE_QUAD + np.float32([120, 40])}


def reprojection(cfg, quad, seed=0) -> dict:
    """Known points -> camera (true transform) -> board (computed H). Errors in mm."""
    img, H_true = th.camera_view(real_texture(cfg), quad, seed=seed)
    hg.reset_homography()
    H = hg.compute_homography(img, cfg)
    pts = known_points(cfg)
    cam = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H_true)
    back = cv2.perspectiveTransform(cam, H).reshape(-1, 2)
    err_mm = np.hypot(*(back - pts).T) / px_per_mm(cfg)
    return {"img": img, "H": H, "pts": pts, "back": back, "err_mm": err_mm,
            "max": float(err_mm.max()), "mean": float(err_mm.mean())}


def draw_reprojection(cfg, r) -> np.ndarray:
    """Rectified board with the known points: dot colour = error (green ok, red > limit),
    line = error vector x20."""
    img = hg.warp_board(r["img"], r["H"], cfg)
    for p, q, e in zip(r["pts"], r["back"], r["err_mm"]):
        p, q = np.float32(p), np.float32(q)
        tip = p + 20 * (q - p)
        colour = (0, 170, 0) if e <= MAX_REPROJ_MM else (0, 0, 220)
        cv2.line(img, tuple(np.int32(p)), tuple(np.int32(tip)), (255, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.int32(p)), 3, colour, -1, cv2.LINE_AA)
    return img


class TestFR2002(unittest.TestCase):
    """FR-2.002 Image-to-board calibration: the transform from camera image to board coordinates."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.cfg["homography"]["corner_rotation"] = 0
        cls.results = {name: reprojection(cls.cfg, q, seed=i) for i, (name, q) in enumerate(scenes().items())}
        n = len(known_points(cls.cfg))
        print(f"\n\nFR-2.002 reprojection error on {n} known board points (limit {MAX_REPROJ_MM} mm)")
        for name, r in cls.results.items():
            print(f"  [{'PASS' if r['max'] <= MAX_REPROJ_MM else 'FAIL'}] {name:<22} "
                  f"mean {r['mean']:.2f} mm  max {r['max']:.2f} mm")
        save_grid("fr2002_calibration",
                  [header(draw_reprojection(cls.cfg, r), f"{name}: mean {r['mean']:.2f}, max {r['max']:.2f} mm",
                          r["max"] <= MAX_REPROJ_MM) for name, r in cls.results.items()], cols=3, scale=0.6,
                  title=f"FR-2.002 - reprojection error on known board points (limit {MAX_REPROJ_MM} mm)\n"
                        "dot: known point (green ok, red over limit), magenta line: error x20")

    def test_reprojection_error(self):
        for name, r in self.results.items():
            with self.subTest(scene=name):
                self.assertLessEqual(r["max"], MAX_REPROJ_MM, f"max {r['max']:.2f} mm")


# =========================================================================== FR-2.003 (simulation)
def wall_corridor_agreement(cfg, texture) -> dict:
    """Walls of the real texture vs the maze grid built from the level camera view of it.
    walls: red wall pixels of the texture inside the maze square that fall on an obstacle cell (100 %).
    corridors: cells on the centre line of the corridors (medial axis of the floor: local maxima of
               the distance to the red walls, farther than 45 % of CORRIDOR_MM) that are free (100 %)."""
    hg.reset_homography()
    view = tilted_view(cfg, texture, 0.0, 0.0)
    warped = hg.warp_board(view, hg.compute_homography(view, cfg), cfg)
    grid, grid_return, openings, box = tmb.build_map(warped, cfg)
    x0, y0, x1, y1 = box
    c = int(cfg["board"]["grid_cell_px"])
    hsv = cv2.cvtColor(texture, cv2.COLOR_BGR2HSV)
    red = tmb.build_hsv_mask(hsv, cfg["hsv_ranges"]["wall_inner_red"]) > 0
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(red)
    inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)
    wall_cells = grid[np.minimum(ys[inside] // c, grid.shape[0] - 1), np.minimum(xs[inside] // c, grid.shape[1] - 1)]
    dist = cv2.distanceTransform((~red).astype(np.uint8), cv2.DIST_L2, 5)
    far = 0.45 * CORRIDOR_MM * px_per_mm(cfg)
    ridge = (dist >= cv2.dilate(dist, np.ones((5, 5), np.uint8)) - 0.5) & (dist > far)   # medial axis
    m = _wall_band_px(cfg) + c
    ry, rx = np.nonzero(ridge)
    keep = (rx > x0 + m) & (rx < x1 - m) & (ry > y0 + m) & (ry < y1 - m)
    corridor = np.zeros(grid.shape, bool)
    corridor[np.minimum(ry[keep] // c, grid.shape[0] - 1), np.minimum(rx[keep] // c, grid.shape[1] - 1)] = True
    return {"grid": grid, "map": (grid, grid_return, openings, box), "warped": warped,
            "walls": float((wall_cells == 1).mean()), "corridors": float((grid[corridor] == 0).mean()),
            "n_corridor": int(corridor.sum())}


def _wall_band_px(cfg) -> int:
    from vision.map_builder import _wall_band_px as band
    return band(cfg)


class TestFR2003(unittest.TestCase):
    """FR-2.003 Layout extraction: a discrete grid that tells free corridors from walls."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = tmb.prepare_config(tmb.load_settings())
        cls.synth = wall_corridor_agreement(cls.cfg, real_texture(cls.cfg))
        tiles = [header(tmb.overlay(cls.synth["warped"], *cls.synth["map"]),
                        f"real texture via camera: walls {cls.synth['walls']:.1%}, corridors {cls.synth['corridors']:.1%}",
                        cls.synth["walls"] == 1.0 and cls.synth["corridors"] == 1.0)]
        print(f"\n\nFR-2.003 real texture via the camera: wall pixels on obstacle cells {cls.synth['walls']:.1%}, "
              f"corridor cells free {cls.synth['corridors']:.1%} ({cls.synth['n_corridor']} cells)")
        cls.real = {}
        for p in PHOTOS:
            frame = imread(p)
            if frame is None:
                continue
            hg.reset_homography()
            frame = hg.apply_calibration(frame, cls.cfg)
            warped = hg.warp_board(frame, hg.compute_homography(frame, cls.cfg), cls.cfg)
            print(f"  real photo {p.stem}:")
            rep = tmb.Report()
            res = tmb.check_map(rep, warped, cls.cfg, n_openings=4)
            cls.real[p.stem] = rep.rows
            if res is not None:
                tiles.append(header(tmb.overlay(warped, *res), f"{p.stem}: {sum(rep.rows)}/{len(rep.rows)} checks",
                                    all(rep.rows)))
        save_grid("fr2003_grid", tiles, cols=4, scale=0.55,
                  title="FR-2.003 - maze grid: green = free corridor (maze), orange = free return lane, grey = wall\n"
                        "letters: gaps of the red frame")

    def test_grid_format(self):
        self.assertTrue(tmb.grid_format_ok(self.synth["grid"], self.cfg))

    def test_walls_are_obstacles(self):
        self.assertEqual(self.synth["walls"], 1.0, f"{self.synth['walls']:.1%} of the wall pixels")

    def test_corridors_are_free(self):
        self.assertEqual(self.synth["corridors"], 1.0, f"{self.synth['corridors']:.1%} of the corridor cells")

    def test_real_photos(self):
        """test_map_builder checks 4-8: maze square, 4 gaps, grid format and free floor, maze/return
        separation, every gap connected to the others."""
        self.assertTrue(self.real, "no photos in experiments/")
        for name, rows in self.real.items():
            with self.subTest(photo=name):
                self.assertTrue(all(rows), f"{sum(rows)}/{len(rows)} checks")


# =========================================================================== FR-2.004 (simulation)
def control_points(cfg, texture) -> dict:
    """Control points on the homography plane (top of the red walls of the real maze), not the 4
    outer corners: the N_CONTROL_POINTS strongest corners of the red-wall mask of the texture.
    name -> (x, y) canvas px."""
    red = (hg._red_mask(texture, cfg) > 0).astype(np.uint8) * 255
    pts = cv2.goodFeaturesToTrack(red, 4 * N_CONTROL_POINTS, 0.2, 40).reshape(-1, 2)
    outer = np.float32(cfg["board"]["red_corner_dst_px"])
    h, w = red.shape
    m = PATCH_PX + SEARCH_PX
    keep = [p for p in pts if np.hypot(*(outer - p).T).min() > 40 and m <= p[0] < w - m and m <= p[1] < h - m]
    keep = sorted(keep[:N_CONTROL_POINTS], key=lambda p: (round(p[1] / 40), p[0]))
    return {f"P{i + 1:02d}": (float(p[0]), float(p[1])) for i, p in enumerate(keep)}


def measure_point(warped: np.ndarray, texture: np.ndarray, p) -> tuple[float, float] | None:
    """Where the texture patch around p is in the rectified image: normalised cross-correlation in a
    window SEARCH_PX around p, sub-pixel peak (parabola). None if the match is poor."""
    x, y = int(round(p[0])), int(round(p[1]))
    tpl = texture[y - PATCH_PX:y + PATCH_PX + 1, x - PATCH_PX:x + PATCH_PX + 1]
    win = warped[y - PATCH_PX - SEARCH_PX:y + PATCH_PX + SEARCH_PX + 1,
                 x - PATCH_PX - SEARCH_PX:x + PATCH_PX + SEARCH_PX + 1]
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (mx, my) = cv2.minMaxLoc(res)
    if score < 0.6:
        return None

    def sub(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-9 else 0.5 * (a - c) / d

    dx = sub(res[my, mx - 1], res[my, mx], res[my, mx + 1]) if 0 < mx < res.shape[1] - 1 else 0.0
    dy = sub(res[my - 1, mx], res[my, mx], res[my + 1, mx]) if 0 < my < res.shape[0] - 1 else 0.0
    return x - SEARCH_PX + mx + dx + (p[0] - x), y - SEARCH_PX + my + dy + (p[1] - y)


def tilted_view(cfg, canvas, pitch_deg, roll_deg, seed=0) -> np.ndarray:
    """Camera image of the canvas plane tilted by pitch (about the canvas x axis) and roll (about
    the canvas y axis), seen by a fixed pinhole camera CAMERA_HEIGHT_MM above the board centre."""
    K = np.asarray(cfg["camera"]["camera_matrix"], float)
    ppm = px_per_mm(cfg)
    (x0, y0), _, (x1, y1), _ = np.asarray(cfg["board"]["red_corner_dst_px"], float)
    cu, cv_ = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = canvas.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    p, r = np.radians(pitch_deg), np.radians(roll_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Ry = np.array([[np.cos(r), 0, np.sin(r)], [0, 1, 0], [-np.sin(r), 0, np.cos(r)]])
    pivot = np.array([0.0, 0.0, -PIVOT_BELOW_MM])
    P = np.column_stack([(corners[:, 0] - cu) / ppm, (corners[:, 1] - cv_) / ppm, np.zeros(4)])
    P = (P - pivot) @ (Ry @ Rx).T + pivot                            # board points in mm, z up
    depth = CAMERA_HEIGHT_MM - P[:, 2]
    img_pts = np.float32(np.column_stack([K[0, 0] * P[:, 0] / depth + K[0, 2],
                                          K[1, 1] * P[:, 1] / depth + K[1, 2]]))
    H_true = cv2.getPerspectiveTransform(corners, img_pts)
    img = cv2.warpPerspective(canvas, H_true, th.CAMERA_SIZE, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(90, 90, 90))
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, 4.0, img.shape), 0, 255).astype(np.uint8)


def tilt_sequence(max_tilt) -> list[tuple[str | None, float, float]]:
    """Frames (pose name or None, pitch, roll): level, then each extreme and back, TILT_STEP_DEG apart."""
    steps = int(round(max_tilt / TILT_STEP_DEG))
    seq = [("level", 0.0, 0.0)]
    for name, dp, dr in (("pitch +max", 1, 0), ("pitch -max", -1, 0), ("roll +max", 0, 1), ("roll -max", 0, -1)):
        ramp = [k * TILT_STEP_DEG for k in range(1, steps + 1)]
        seq += [(None, dp * a, dr * a) for a in ramp[:-1]] + [(name, dp * max_tilt, dr * max_tilt)]
        seq += [(None, dp * a, dr * a) for a in ramp[::-1][1:]] + [(None, 0.0, 0.0)]
    return seq


def measure_tilts(cfg) -> dict:
    """Runs the tilt sequence with compute_homography on every frame and measures the control points
    at each named pose. Returns pose -> {errors, warped, measured, status}."""
    canvas = real_texture(cfg)
    pts = control_points(cfg, canvas)
    max_tilt = float(cfg["control"]["max_tilt_deg"])
    hg.reset_homography()
    out = {}
    for i, (name, pitch, roll) in enumerate(tilt_sequence(max_tilt)):
        img = tilted_view(cfg, canvas, pitch, roll, seed=i)
        H = hg.compute_homography(img, cfg)
        if name is None:
            continue
        warped = hg.warp_board(img, H, cfg)
        meas, err = {}, {}
        for k, (x, y) in pts.items():
            m = measure_point(warped, canvas, (x, y))
            meas[k] = m
            err[k] = float("inf") if m is None else float(np.hypot(m[0] - x, m[1] - y) / px_per_mm(cfg))
        e = np.array(list(err.values()))
        fin = e[np.isfinite(e)]
        out[name] = {"pitch": pitch, "roll": roll, "warped": warped, "measured": meas, "err": err, "points": pts,
                     "max": float(e.max()), "mean": float(e[np.isfinite(e)].mean()), "status": hg.get_status(), 
                     "p95": float(np.percentile(fin, 95)) if len(fin) else float("inf"), "found": len(fin) / len(e)}
    return out


def draw_tilt(cfg, r) -> np.ndarray:
    """Rectified image at one pose. Green ring: real control point. Magenta dot: measured.
    Line: error x20."""
    img = r["warped"].copy()
    for k, (x, y) in r["points"].items():
        cv2.circle(img, (int(round(x)), int(round(y))), 7, (0, 170, 0), 2, cv2.LINE_AA)
        m = r["measured"][k]
        if m is None:
            cv2.drawMarker(img, (int(x), int(y)), (0, 0, 220), cv2.MARKER_TILTED_CROSS, 18, 3)
            continue
        tip = (np.array(m) - (x, y)) * 20 + (x, y)
        cv2.line(img, (int(round(x)), int(round(y))), tuple(int(v) for v in tip), (255, 0, 255), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(round(v)) for v in m), 3, (255, 0, 255), -1, cv2.LINE_AA)
    return img


class TestFR2004(unittest.TestCase):
    """FR-2.004 Validity under tilt: the image-to-board mapping stays valid over the whole tilt
    range with the camera fixed outside the platform (homography recomputed every frame)."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.cfg["homography"]["corner_rotation"] = 0
        cls.res = measure_tilts(cls.cfg)
        n = len(next(iter(cls.res.values()))["points"])
        print(f"\n\nFR-2.004 control points ({n} red-wall corners of the real maze, not the 4 outer ones) at "
              f"+-{cls.cfg['control']['max_tilt_deg']} deg, camera {CAMERA_HEIGHT_MM:.0f} mm (limit {MAX_TILT_ERR_MM} mm)")
        for name, r in cls.res.items():
            print(f"  [{'PASS' if r['max'] <= MAX_TILT_ERR_MM else 'FAIL'}] {name:<11} pitch {r['pitch']:+5.1f} "
                  f"roll {r['roll']:+5.1f}  mean {r['mean']:.2f} mm  max {r['max']:.2f} mm  (H {r['status']})")
        save_grid("fr2004_tilt",
                  [header(draw_tilt(cls.cfg, r), f"{name}: mean {r['mean']:.2f}, max {r['max']:.2f} mm",
                          r["max"] <= MAX_TILT_ERR_MM) for name, r in cls.res.items()], cols=3, scale=0.6,
                  title=f"FR-2.004 - control points measured on the rectified image (limit {MAX_TILT_ERR_MM} mm)\n"
                        "green ring: real position, magenta: measured, line: error x20")

    def test_error_at_every_tilt(self):
        for name, r in self.res.items():
            with self.subTest(pose=name):
                self.assertLessEqual(r["mean"], MAX_TILT_ERR_MM, f"mean {r['mean']:.2f} mm")
                self.assertLessEqual(r["p95"], P95_TILT_ERR_MM, f"p95 {r['p95']:.2f} mm")
                self.assertGreaterEqual(r["found"], MIN_FOUND, f"found {r['found']:.0%} of the points")

    def test_homography_recomputed_every_frame(self):
        """Tilted poses come from tracking the corners frame by frame, as in main.py."""
        for name, r in self.res.items():
            if name != "level":
                with self.subTest(pose=name):
                    self.assertEqual(r["status"], "tracked")


# =========================================================================== camera versions
SETTLE_FRAMES = 45         # FR-2.004 live: frames held at each pose before measuring (1.5 s)


def _live(cls_name):
    if os.environ.get("FR002_LIVE") != "1":
        raise unittest.SkipTest("camera test: run with --live")
    cam = os.environ.get("FR002_CAMERA")
    return load_config(), (None if cam in (None, "") else int(cam))


class TestFR2003Live(unittest.TestCase):
    """FR-2.003 with the camera: grid of the empty board, checks 4-8 of test_map_builder."""

    @classmethod
    def setUpClass(cls):
        cfg, cam_id = _live("FR-2.003")
        cfg = tmb.prepare_config(cfg)
        print("\n\nFR-2.003 live: empty board (no marble, no hands). Starting in 5 s...")
        time.sleep(5)
        cam = game_main.Camera(cfg, cam_id)
        try:
            hg.reset_homography()
            board = cam.empty_board(10)
        finally:
            cam.release()
        cls.rep = tmb.Report()
        res = tmb.check_map(cls.rep, board, cfg, n_openings=4)
        if res is not None:
            save_grid("fr2003_grid_live", [header(tmb.overlay(board, *res),
                      f"camera: {sum(cls.rep.rows)}/{len(cls.rep.rows)} checks", all(cls.rep.rows))], cols=1,
                      title="FR-2.003 live - maze grid from the camera\n"
                            "green: free maze cell, orange: free return lane, grey: wall", scale=0.8)

    def test_map_checks(self):
        self.assertTrue(self.rep.rows and all(self.rep.rows), f"{sum(self.rep.rows)}/{len(self.rep.rows)} checks")


class TestFR2004Live(unittest.TestCase):
    """FR-2.004 with the real platform: control points at +-tilt vs their level position."""

    @classmethod
    def setUpClass(cls):
        cfg, cam_id = _live("FR-2.004")
        tilt = float(os.environ.get("FR002_TILT") or cfg["control"]["max_tilt_deg"])
        print(f"\n\nFR-2.004 live: platform powered, NO marble, +-{tilt} deg. Starting in 5 s...")
        time.sleep(5)
        cam = game_main.Camera(cfg, cam_id)
        bridge = game_main.open_bridge(cfg, os.environ.get("FR002_PORT") or None)

        def frames(n, pitch, roll):              # one command per frame (~30 Hz, keeps the watchdog quiet)
            out = []
            for _ in range(n):
                bridge.send_tilt(pitch, roll)
                c = cam.canvas()
                if c is not None:
                    out.append(c)
            return out

        cls.res = {}
        prev = (0.0, 0.0)
        try:
            hg.reset_homography()
            frames(30, 0.0, 0.0)
            ref = np.mean(frames(10, 0.0, 0.0), axis=0).astype(np.uint8)
            pts = control_points(cfg, ref)
            for name, p, r in (("level", 0, 0), ("pitch +max", tilt, 0), ("pitch -max", -tilt, 0),
                               ("roll +max", 0, tilt), ("roll -max", 0, -tilt)):
                for k in range(1, 31):                                     # 1 s ramp
                    frames(1, prev[0] + (p - prev[0]) * k / 30, prev[1] + (r - prev[1]) * k / 30)
                prev = (p, r)
                frames(SETTLE_FRAMES, p, r)
                warped = np.mean(frames(5, p, r), axis=0).astype(np.uint8)
                meas = {k: measure_point(warped, ref, q) for k, q in pts.items()}
                err = {k: float("inf") if m is None else float(np.hypot(m[0] - pts[k][0], m[1] - pts[k][1]) / px_per_mm(cfg))
                       for k, m in meas.items()}
                e = np.array(list(err.values()))
                fin = e[np.isfinite(e)]
                cls.res[name] = {"pitch": p, "roll": r, "warped": warped, "measured": meas, "err": err, "points": pts,
                                 "max": float(e.max()), "mean": float(e[np.isfinite(e)].mean()), "status": hg.get_status(), 
                                 "p95": float(np.percentile(fin, 95)) if len(fin) else float("inf"), "found": len(fin) / len(e)}
            for k in range(1, 31):
                frames(1, prev[0] * (1 - k / 30), prev[1] * (1 - k / 30))
        finally:
            bridge.close()
            cam.release()
        print(f"FR-2.004 live: {len(pts)} control points, +-{tilt} deg (limit {MAX_TILT_ERR_MM} mm)")
        for name, r in cls.res.items():
            print(f"  [{'PASS' if r['max'] <= MAX_TILT_ERR_MM else 'FAIL'}] {name:<11} mean {r['mean']:.2f} mm  "
                  f"max {r['max']:.2f} mm  (H {r['status']})")
        save_grid("fr2004_tilt_live",
                  [header(draw_tilt(cfg, r), f"{name}: mean {r['mean']:.2f}, max {r['max']:.2f} mm",
                          r["max"] <= MAX_TILT_ERR_MM) for name, r in cls.res.items()], cols=3, scale=0.6,
                  title=f"FR-2.004 live - control points vs level position (limit {MAX_TILT_ERR_MM} mm)\n"
                        "green ring: level position, magenta: measured at the pose, line: error x20")

    def test_error_at_every_tilt(self):
        for name, r in self.res.items():
            with self.subTest(pose=name):
                self.assertLessEqual(r["mean"], MAX_TILT_ERR_MM, f"mean {r['mean']:.2f} mm")
                self.assertLessEqual(r["p95"], P95_TILT_ERR_MM, f"p95 {r['p95']:.2f} mm")
                self.assertGreaterEqual(r["found"], MIN_FOUND, f"found {r['found']:.0%} of the points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--live", action="store_true", help="also run FR-2.001 with the camera")
    ap.add_argument("--camera", default="", help="camera id (default: settings.yaml)")
    ap.add_argument("--seconds", default=str(LIVE_SECONDS), help="FR-2.001 measuring time")
    ap.add_argument("--port", default="", help="FR-2.004 live: serial port (default: settings.yaml)")
    ap.add_argument("--tilt", default="", help="FR-2.004 live: tilt in deg (default: control.max_tilt_deg)")
    args, rest = ap.parse_known_args()
    os.environ.update(FR002_LIVE="1" if args.live else "0", FR002_CAMERA=args.camera, FR002_SECONDS=args.seconds,
                      FR002_PORT=args.port, FR002_TILT=args.tilt)
    unittest.main(argv=[sys.argv[0]] + rest)
