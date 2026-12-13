"""Test of solver/vision/map_builder.py with the camera and the real board.

Current setup: NO ArUco markers. Red maze walls, blue return lane, white floor, no marble.
The board is found from its walls: the outer outline of the red + blue walls has 4 long sides
(left = red maze wall; top, right, bottom = blue lane). Their intersections are the 4 corners of
the outer frame, which are mapped to board.aruco_dst_pts (the canvas frame corners). The image is
then turned so that the red side is on the LEFT (same orientation as the board drawing).
Lens undistortion uses vision/homography.py (apply_calibration, camera_matrix from settings.yaml).
When the ArUco markers are on the board, --aruco uses vision/homography.compute_homography instead.

Copy this file to tests/ in the repo and run from the repo root:

    python tests/test_map_builder.py                    # camera id from config/settings.yaml
    python tests/test_map_builder.py --camera 0         # another camera
    python tests/test_map_builder.py --inflation 10     # try another wall_inflation_px (maze)
    ... --return-inflation 18                           # another inflation only for the return lane
    python tests/test_map_builder.py --click            # mark the 4 outer corners with the mouse
    python tests/test_map_builder.py --aruco            # board WITH the 4 ArUco (homography.py)
    python tests/test_map_builder.py --image photo.png  # a saved camera photo
    python tests/test_map_builder.py --warped experiments/board_warped_X.png   # image ALREADY rectified by
                                                        # the homography (640x661): tests only map_builder
    ... --no-return                                     # skip the return-lane checks (lane not visible yet)
    ... --red-smin 50                                   # try another minimum saturation for the red walls

  Checks (PASS / FAIL, with a hint when something fails):
    1. Camera: frames arrive at the configured resolution.
    2. Board detection: the 4 outer corners are found in >= 90 % of the frames.
    3. Stability: the detected corners move less than 1.5 px between frames.
    4. Maze square: the red walls are found and the square covers a sensible part of the canvas.
    5. Openings: find_openings finds the expected number of gaps (--openings, default 4).
    6. Grids: shape (132, 128), uint8, only 0/1, a sensible amount of free floor.
    7. Separation: no free maze-grid cell outside the red square, no free return-grid cell inside.
    8. Connectivity: every pair of openings is connected through the maze grid AND the return grid.
    9. Repeatability: two maps built from different frames differ in < 1 % of the cells.
  Saves images in tests/output/ and shows the result. Exit code 0 if everything passes.

Unit tests without camera (synthetic board):
    python -m unittest tests.test_map_builder -v
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / "solver" if (ROOT / "solver").is_dir() else ROOT     # repo layout or a flat copy
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from utils import build_hsv_mask  # noqa: E402
try:                                   # repo: solver/vision/homography.py
    from vision.homography import apply_calibration, compute_homography, warp_board as warp_aruco  # noqa: E402
except ImportError:                    # flat copy without homography.py
    apply_calibration = compute_homography = warp_aruco = None
from vision.map_builder import (build_occupancy_grid, build_return_grid, find_openings,  # noqa: E402
                                _segment, _maze_box, _wall_band_px)

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
N_FRAMES_DETECT = 60         # frames for checks 1-3
MAP_FRAMES = 15              # frames combined (median) to build one map
WARMUP_FRAMES = 20           # discarded while the camera adjusts exposure
DETECT_MIN_RATE = 0.90
JITTER_MAX_PX = 1.5
REPEAT_MAX_DIFF = 0.01
MAZE_MIN_FRACTION = 0.40     # maze square >= 40 % of canvas width and height
FREE_RANGE = (0.10, 0.80)    # fraction of free cells inside the maze square
MIN_WALL_BLOB = 2e-4         # wall blobs smaller than this fraction of the frame are noise
DEFAULT_WALL_THICKNESS_MM = 5.0   # docs/architecture.md (walls 5 mm) if settings.yaml lacks it


# ============================================================================ config
def load_settings(path: str | None = None) -> dict:
    """settings.yaml from --config, solver/config/ or <repo>/config/ (utils.load_config looks
    only in solver/config/, which does not exist in the repo)."""
    candidates = [Path(path)] if path else [CODE / "config" / "settings.yaml", ROOT / "config" / "settings.yaml"]
    for p in candidates:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            cfg["_path"] = str(p)
            return cfg
    raise FileNotFoundError(f"settings.yaml not found in {[str(c) for c in candidates]}")


def prepare_config(cfg: dict, inflation: int | None = None, aruco: bool = False,
                   return_inflation: int | None = None) -> dict:
    """Test settings: ArUco corners masked only if the markers are on the board; defaults for
    keys missing in an older settings.yaml."""
    cfg = copy.deepcopy(cfg)
    b = cfg["board"]
    b["aruco_mask"] = bool(aruco)
    if "wall_thickness_mm" not in b:
        print(f"NOTE: board.wall_thickness_mm missing in settings.yaml -> using {DEFAULT_WALL_THICKNESS_MM}")
        b["wall_thickness_mm"] = DEFAULT_WALL_THICKNESS_MM
    if inflation is not None:
        b["wall_inflation_px"] = int(inflation)
    if return_inflation is not None:
        b["return_inflation_px"] = int(return_inflation)
    return cfg


# ============================================================================ board detection (no ArUco)
def undistort(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Lens undistortion: homography.apply_calibration if available, same maths otherwise."""
    if apply_calibration is not None:
        return apply_calibration(frame, cfg)
    cam = cfg.get("camera", {})
    K, d = cam.get("camera_matrix") or [], cam.get("dist_coeffs") or []
    if len(K) == 0 or len(d) == 0:
        return frame
    return cv2.undistort(frame, np.asarray(K, float), np.asarray(d, float))


def wall_mask(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Red + blue walls in the camera image, without small specks."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    r = cfg["hsv_ranges"]
    m = ((build_hsv_mask(hsv, r["wall_inner_red"]) > 0) | (build_hsv_mask(hsv, r["wall_outer_blue"]) > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = MIN_WALL_BLOB * m.size
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def _intersect(l1, l2):
    (x1, y1), (x2, y2) = l1
    (x3, y3), (x4, y4) = l2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    a, b = x1 * y2 - y1 * x2, x3 * y4 - y3 * x4
    return np.array([(a * (x3 - x4) - (x1 - x2) * b) / den, (a * (y3 - y4) - (y1 - y2) * b) / den])


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Orders 4 points as top-left, top-right, bottom-right, bottom-left in the image."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def outline_corners(frame: np.ndarray, cfg: dict) -> np.ndarray | None:
    """4 outer corners of the board (image order TL, TR, BR, BL), or None.

    Convex hull of all walls -> polygon -> the 4 longest sides are the 4 sides of the outer frame
    (the 2 short sides are where the board has no wall at the corner). Consecutive long sides
    are intersected to get the corners."""
    m = wall_mask(frame, cfg)
    pts = cv2.findNonZero(m.astype(np.uint8))
    if pts is None or len(pts) < 100:
        return None
    hull = cv2.convexHull(pts)
    poly = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(float)
    if len(poly) < 4:
        return None
    edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
    lengths = [np.hypot(*(b - a)) for a, b in edges]
    longest = sorted(np.argsort(lengths)[-4:])                 # keep hull order
    sides = [edges[i] for i in longest]
    corners = [_intersect(sides[k], sides[(k + 1) % 4]) for k in range(4)]
    if any(c is None for c in corners):
        return None
    corners = order_corners(np.array(corners))
    h, w = frame.shape[:2]
    if not cv2.isContourConvex(corners.reshape(-1, 1, 2)) or cv2.contourArea(corners) < 0.95 * cv2.contourArea(hull):
        return None
    if (corners < -0.2 * max(h, w)).any() or (corners > 1.2 * max(h, w)).any():
        return None
    return corners


def homography_from_corners(frame: np.ndarray, corners: np.ndarray, cfg: dict) -> np.ndarray:
    """H image -> canvas. Of the 4 possible rotations, picks the one with the red maze wall on
    the LEFT side of the canvas (the other three sides are the blue return lane)."""
    b = cfg["board"]
    dst = np.float32(b["aruco_dst_pts"])
    W, H = int(b["canvas_width"]), int(b["canvas_height"])
    x0, y0 = dst.min(0).astype(int)
    x1, y1 = dst.max(0).astype(int)
    band = 2 * _wall_band_px(cfg)
    best, best_score = None, -1.0
    for k in range(4):
        Hm = cv2.getPerspectiveTransform(np.roll(corners, -k, axis=0), dst)
        hsv = cv2.cvtColor(cv2.warpPerspective(frame, Hm, (W, H)), cv2.COLOR_BGR2HSV)
        red = build_hsv_mask(hsv, cfg["hsv_ranges"]["wall_inner_red"]) > 0
        score = red[y0:y1, x0:x0 + band].mean() - red[y0:y1, x1 - band:x1].mean()
        if score > best_score:
            best, best_score = Hm, score
    return best


def warp(frame: np.ndarray, Hm: np.ndarray, cfg: dict) -> np.ndarray:
    b = cfg["board"]
    return cv2.warpPerspective(frame, Hm, (int(b["canvas_width"]), int(b["canvas_height"])),
                               flags=cv2.INTER_LINEAR, borderValue=(90, 90, 90))


def click_corners(frame: np.ndarray) -> np.ndarray | None:
    """Fallback: the user clicks the 4 outer corners of the board (any order)."""
    pts, scale = [], min(1.0, 1280 / frame.shape[1])
    shown = cv2.resize(frame, None, fx=scale, fy=scale)
    win = "Click the 4 OUTER corners of the board (ESC = cancel)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, lambda ev, x, y, *_: pts.append((x / scale, y / scale)) if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4 else None)
    while len(pts) < 4:
        vis = shown.copy()
        for p in pts:
            cv2.circle(vis, (int(p[0] * scale), int(p[1] * scale)), 6, (0, 255, 0), -1)
        cv2.imshow(win, vis)
        if cv2.waitKey(30) & 0xFF == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    return order_corners(np.array(pts))


# ============================================================================ map checks (pure)
def maze_box(warped: np.ndarray, cfg: dict):
    return _maze_box(_segment(warped, cfg)["red"], _wall_band_px(cfg) ** 2)


def build_map(warped, cfg):
    grid = build_occupancy_grid(warped, cfg)
    return grid, build_return_grid(warped, cfg), find_openings(warped, cfg), maze_box(warped, cfg)


def grid_format_ok(grid: np.ndarray, cfg: dict) -> bool:
    b = cfg["board"]
    shape = (int(b["canvas_height"]) // int(b["grid_cell_px"]), int(b["canvas_width"]) // int(b["grid_cell_px"]))
    return grid.shape == shape and grid.dtype == np.uint8 and set(np.unique(grid)).issubset({0, 1})


def cell_of(p_px, cfg: dict):
    c = int(cfg["board"]["grid_cell_px"])
    return int(p_px[1] // c), int(p_px[0] // c)


def nearest_free(grid: np.ndarray, rc):
    free = np.argwhere(grid == 0)
    if len(free) == 0:
        return None
    d = (free[:, 0] - rc[0]) ** 2 + (free[:, 1] - rc[1]) ** 2
    return tuple(int(v) for v in free[int(d.argmin())])


def all_connected(grid: np.ndarray, points_px, cfg: dict):
    """(True if all points are in the same free 8-connected region, list of broken pairs)."""
    _, labels = cv2.connectedComponents((grid == 0).astype(np.uint8), connectivity=8)
    labs = []
    for p in points_px:
        rc = nearest_free(grid, cell_of(p, cfg))
        labs.append(-1 if rc is None else int(labels[rc]))
    bad = [(i, j) for i in range(len(labs)) for j in range(i + 1, len(labs)) if labs[i] != labs[j] or labs[i] <= 0]
    return not bad, bad


def separation_ok(grid, grid_return, box, cfg):
    c = int(cfg["board"]["grid_cell_px"])
    m = _wall_band_px(cfg) + c
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    cx, cy = xx * c + c // 2, yy * c + c // 2
    outside = (cx < x0) | (cx > x1) | (cy < y0) | (cy > y1)
    interior = (cx >= x0 + m) & (cx <= x1 - m) & (cy >= y0 + m) & (cy <= y1 - m)
    return bool(not (grid[outside] == 0).any()), bool(not (grid_return[interior] == 0).any())


def free_fraction_in_box(grid, box, cfg) -> float:
    c = int(cfg["board"]["grid_cell_px"])
    x0, y0, x1, y1 = box
    sub = grid[y0 // c:(y1 // c) + 1, x0 // c:(x1 // c) + 1]
    return float((sub == 0).mean()) if sub.size else 0.0


def grid_diff(a, b) -> float:
    return float((a != b).mean())


# ============================================================================ drawing
def overlay(warped, grid, grid_return, openings, box) -> np.ndarray:
    """Green = free in the maze grid, orange = free in the return grid, grey = obstacle."""
    vis = warped.copy()
    c = warped.shape[0] // grid.shape[0]
    up = lambda g: cv2.resize(g.astype(np.uint8), (g.shape[1] * c, g.shape[0] * c), interpolation=cv2.INTER_NEAREST)
    gm, gr = up(grid), up(grid_return)
    z = vis[:gm.shape[0], :gm.shape[1]]
    blocked = (gm == 1) & (gr == 1)
    tint = lambda px, add: np.clip(px * 0.5 + np.array(add), 0, 255).astype(np.uint8)   # clip: no uint8 overflow
    z[blocked] = np.clip(z[blocked] * 0.45 + 85, 0, 255).astype(np.uint8)
    z[gm == 0] = tint(z[gm == 0], [0, 110, 0])
    z[gr == 0] = tint(z[gr == 0], [0, 90, 130])
    cv2.rectangle(vis, tuple(box[:2]), tuple(box[2:]), (0, 0, 0), 1)
    for i, p in enumerate(openings):
        cv2.circle(vis, p, 8, (0, 0, 0), -1)
        cv2.circle(vis, p, 5, (255, 255, 255), -1)
        cv2.putText(vis, chr(65 + i), (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(vis, chr(65 + i), (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


def draw_corners(frame, corners) -> np.ndarray:
    vis = frame.copy()
    if corners is not None:
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 255, 0), 3)
        for p in corners:
            cv2.circle(vis, tuple(int(v) for v in p), 9, (0, 255, 0), -1)
    return vis


# ============================================================================ hardware test
class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail="", hint=""):
        self.rows.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not ok and hint:
            print(f"         -> {hint}")
        return ok

    def summary(self) -> bool:
        print(f"\n{sum(self.rows)}/{len(self.rows)} checks passed.")
        return all(self.rows)


def save(name, img) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUTPUT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.png"
    cv2.imwrite(str(p), img)
    return p


def check_map(rep: Report, warped, cfg, n_openings, check_return: bool = True):
    b = cfg["board"]
    W, H = int(b["canvas_width"]), int(b["canvas_height"])
    try:
        res = build_map(warped, cfg)
    except RuntimeError as e:
        rep.check("4. Maze square (red walls)", False, str(e), "Adjust hsv_ranges.wall_inner_red (tools/color_tuner.py)")
        return None
    grid, grid_return, openings, box = res
    x0, y0, x1, y1 = box
    rep.check("4. Maze square (red walls)", (x1 - x0) >= MAZE_MIN_FRACTION * W and (y1 - y0) >= MAZE_MIN_FRACTION * H,
              f"box x {x0}-{x1}, y {y0}-{y1} px", "Red not detected everywhere (light / HSV) or wrong corners")
    rep.check("5. Openings", len(openings) == n_openings, f"found {len(openings)}: {openings}",
              "More: breaks in the red frame (glare -> lower v_min/s_min of red). Fewer: a gap narrower "
              "than the marble, or something red inside it")
    ff, rf = free_fraction_in_box(grid, box, cfg), float((grid_return == 0).mean())
    fmt = grid_format_ok(grid, cfg) and grid_format_ok(grid_return, cfg)
    rep.check("6. Grids format and free floor", fmt and FREE_RANGE[0] <= ff <= FREE_RANGE[1] and (rf > 0.01 or not check_return),
              f"shape {grid.shape} {grid.dtype}, maze free {ff:.0%}, return free {rf:.0%}",
              "Almost nothing free: shadows/floor taken as wall (HSV too wide) or wall_inflation_px too big")
    sm, sr = separation_ok(grid, grid_return, box, cfg)
    rep.check("7. Separation maze / return", sm and (sr or not check_return),
              f"maze grid closed outside: {sm}, return grid closed inside: {sr}" + ("" if check_return else " (return not checked)"))
    if len(openings) >= 2:
        okm, badm = all_connected(grid, openings, cfg)
        okr, badr = all_connected(grid_return, openings, cfg)
        nm = lambda pairs: ", ".join(f"{chr(65 + i)}-{chr(65 + j)}" for i, j in pairs) or "-"
        rep.check("8. Connectivity between openings", okm and (okr or not check_return),
                  f"maze broken: {nm(badm)}; return broken: {nm(badr) if check_return else 'not checked'}",
                  "A corridor is closed: try --inflation 10, or look for red/blue noise on the floor")
    else:
        rep.check("8. Connectivity between openings", False, "fewer than 2 openings")
    return res


def show(title, img, no_window):
    if not no_window:
        cv2.imshow(title, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def find_board(frame, cfg, args):
    """(corners or None, H or None) for one undistorted frame, in ArUco or wall mode."""
    if args.aruco:
        try:
            Hm = compute_homography(frame, cfg)
        except RuntimeError:
            return None, None
        dst = np.float32(cfg["board"]["aruco_dst_pts"]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(dst, np.linalg.inv(Hm)).reshape(4, 2), Hm
    corners = outline_corners(frame, cfg)
    return corners, None


def run_hardware(args) -> bool:
    cfg = prepare_config(load_settings(args.config), args.inflation, args.aruco, args.return_inflation)
    if args.red_smin is not None:
        cfg["hsv_ranges"]["wall_inner_red"]["s_min"] = int(args.red_smin)
    if args.blue_smin is not None:
        cfg["hsv_ranges"]["wall_outer_blue"]["s_min"] = int(args.blue_smin)
    if args.blue_smax is not None:
        cfg["hsv_ranges"]["wall_outer_blue"]["s_max"] = int(args.blue_smax)
    if args.aruco and compute_homography is None:
        sys.exit("--aruco needs solver/vision/homography.py")
    b = cfg["board"]
    rep = Report()
    print(f"Code: {CODE}\nConfig: {cfg['_path']}\nwall_inflation_px={b['wall_inflation_px']}  "
          f"return_inflation_px={b.get('return_inflation_px', b['wall_inflation_px'])}  "
          f"wall_thickness_mm={b['wall_thickness_mm']}  ball_radius_px={b['ball_radius_px']}  "
          f"red s_min={cfg['hsv_ranges']['wall_inner_red']['s_min']}  "
          f"({'ArUco homography' if args.aruco else 'board found from its walls, no ArUco'})\n")

    if args.warped:
        warped = cv2.imread(args.warped)
        if warped is None:
            sys.exit(f"Cannot open {args.warped}")
        print("Mode: image already rectified by the homography -> only map_builder is tested "
              "(checks 1, 2, 3 and 9 skipped)")
        res = check_map(rep, warped, cfg, args.openings, not args.no_return)
        vis = None
        if res:
            vis = overlay(warped, *res)
            print(f"\nImage: {save(Path(args.warped).stem + '_map', vis)}")
        ok = rep.summary()
        if vis is not None:
            show("map_builder test (green = maze, orange = return) - any key", vis, args.no_window)
        return ok

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot open {args.image}")
        frame = undistort(frame, cfg)
        print("Mode: saved photo (checks 1, 3 and 9 skipped)")
        Hm = None
        corners = click_corners(frame) if args.click else None
        if corners is None and not args.click:
            corners, Hm = find_board(frame, cfg, args)
        save("camera", draw_corners(frame, corners))
        if not rep.check("2. Board detection", corners is not None, "" if corners is None else f"corners {corners.astype(int).tolist()}",
                         "Use --click, or check that the red and blue walls are detected (HSV)"):
            return rep.summary()
        warped = warp(frame, Hm if Hm is not None else homography_from_corners(frame, corners, cfg), cfg)
        save("rectified", warped)
        res = check_map(rep, warped, cfg, args.openings, not args.no_return)
        if res:
            vis = overlay(warped, *res)
            print(f"\nImage: {save('map', vis)}")
        ok = rep.summary()
        if res:
            show("map_builder test (green = maze, orange = return) - any key", vis, args.no_window)
        return ok

    from utils import open_camera
    print("Mode: live camera. Board flat, camera still, NO marble.\n")
    cap = open_camera(cfg, args.camera)
    for _ in range(WARMUP_FRAMES):
        cap.read()

    frames, found = [], []
    for _ in range(N_FRAMES_DETECT):
        ok, fr = cap.read()
        if not ok:
            break
        fr = undistort(fr, cfg)
        frames.append(fr)
        if not args.click:
            found.append(find_board(fr, cfg, args)[0])
    h, w = frames[0].shape[:2] if frames else (0, 0)
    rep.check("1. Camera", len(frames) == N_FRAMES_DETECT and (w, h) == (int(cfg["camera"]["width"]), int(cfg["camera"]["height"])),
              f"{len(frames)} frames at {w}x{h}", "Check camera.id / --camera and the USB cable")
    if not frames:
        return rep.summary()

    if args.click:
        corners = click_corners(frames[-1])
        rep.check("2. Board detection", corners is not None, "manual corners")
        if corners is None:
            return rep.summary()
    else:
        good = [c for c in found if c is not None]
        rate = len(good) / len(found)
        rep.check("2. Board detection", rate >= DETECT_MIN_RATE, f"corners found in {rate:.0%} of frames",
                  "ArUco: all 4 visible with a white border. Walls: red/blue HSV, whole board in the image, or use --click")
        if not good:
            save("camera", frames[-1])
            return rep.summary()
        stack = np.stack(good)
        corners = np.median(stack, axis=0).astype(np.float32)
        jitter = float(np.linalg.norm(stack.std(axis=0), axis=1).max())
        rep.check("3. Stability (corner jitter)", jitter < JITTER_MAX_PX, f"max {jitter:.2f} px",
                  "Camera or board moving, autofocus/exposure changing, or wall color flickering at the edges")
    save("camera", draw_corners(frames[-1], corners))
    if args.aruco:   # H from the median corners, same dst points as homography.compute_homography
        Hm = cv2.getPerspectiveTransform(np.float32(corners), np.float32(cfg["board"]["aruco_dst_pts"]))
    else:
        Hm = homography_from_corners(frames[-1], corners, cfg)

    def median_warp():
        st = []
        while len(st) < MAP_FRAMES:
            ok, fr = cap.read()
            if not ok:
                break
            st.append(undistort(fr, cfg))
        return warp(np.median(np.stack(st), axis=0).astype(np.uint8), Hm, cfg)

    warped = median_warp()
    save("rectified", warped)
    res = check_map(rep, warped, cfg, args.openings, not args.no_return)
    vis = None
    if res:
        g2, r2, *_ = build_map(median_warp(), cfg)
        d = max(grid_diff(res[0], g2), grid_diff(res[1], r2))
        rep.check("9. Repeatability", d < REPEAT_MAX_DIFF, f"{d:.2%} of cells differ",
                  "Flickering light, or HSV thresholds right at the edge of the wall colors")
        vis = overlay(warped, *res)
        print(f"\nImages: {save('map', vis)}  (+ _camera.png, _rectified.png)")
    cap.release()
    ok = rep.summary()
    if vis is not None:
        show("map_builder test (green = maze, orange = return) - any key", vis, args.no_window)
    return ok


# ============================================================================ unit tests (no camera)
def hsv_to_bgr(h, s, v):
    return tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


WHITE = (245, 245, 245)


def synthetic_board(cfg, floor=WHITE) -> np.ndarray:
    """Rectified 640x661 board like the real one: red maze square touching the left side of the
    frame (1 gap on top, 3 at the bottom), blue return lane on top, right and bottom touching the
    frame, white floor. Outside the frame: grey (table)."""
    b = cfg["board"]
    W, H = int(b["canvas_width"]), int(b["canvas_height"])
    t = _wall_band_px(cfg)
    red, blue = hsv_to_bgr(0, 255, 220), hsv_to_bgr(115, 230, 120)
    img = np.full((H, W, 3), 90, np.uint8)
    cv2.rectangle(img, (20, 20), (620, 641), floor, -1)
    r = lambda p, q, col: cv2.rectangle(img, p, (q[0] - 1, q[1] - 1), col, -1)
    x0, y0, x1, y1 = 20, 90, 540, 580
    r((x0, y0), (260, y0 + t), red); r((320, y0), (x1, y0 + t), red)                   # top, gap 260-320
    for a, c in ((x0, 80), (140, 280), (340, 460)):                                     # bottom gaps 80-140,
        r((a, y1 - t), (c, y1), red)                                                    # 280-340, 460-527
    r((x0, y0), (x0 + t, y1), red); r((x1 - t, y0), (x1, y1), red)                      # left / right
    r((200, y0), (200 + t, 380), red); r((300, 250), (x1, 250 + t), red); r((360, 420), (360 + t, y1), red)
    k = 5
    r((230, 20), (230 + k, y0), blue); r((230, 20), (621, 20 + k), blue)               # return lane
    r((621 - k, 20), (621, 642), blue); r((60, 642 - k), (621, 642), blue); r((60, y1), (60 + k, 642), blue)
    return img


def camera_view(board: np.ndarray, rot90: int = 1, seed: int = 0) -> np.ndarray:
    """Puts the board in a 1280x720 camera frame: turned rot90 x 90 deg, perspective, table
    background, blur and noise."""
    frame_part = board[20:642, 20:621]
    frame_part = np.rot90(frame_part, rot90).copy()
    h, w = frame_part.shape[:2]
    P = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
                                    np.float32([[420, 70], [880, 85], [905, 660], [395, 640]]))
    img = cv2.warpPerspective(frame_part, P, (1280, 720), borderValue=(110, 112, 118))
    img = cv2.GaussianBlur(img, (5, 5), 1.0).astype(float)
    img += np.random.default_rng(seed).normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class TestMapBuilderSynthetic(unittest.TestCase):
    """map_builder on a synthetic rectified board. Expected: 4 openings A (top), B, C, D (bottom)."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = prepare_config(load_settings(), inflation=10)
        cls.cfg["board"].pop("outer_wall_px", None)          # this drawing has another outer wall
        cls.img = synthetic_board(cls.cfg)
        cls.grid = build_occupancy_grid(cls.img, cls.cfg)
        cls.grid_return = build_return_grid(cls.img, cls.cfg)
        cls.openings = find_openings(cls.img, cls.cfg)
        cls.box = maze_box(cls.img, cls.cfg)

    def g(self, grid, x, y):
        return int(grid[cell_of((x, y), self.cfg)])

    def test_grid_format(self):
        self.assertTrue(grid_format_ok(self.grid, self.cfg))
        self.assertTrue(grid_format_ok(self.grid_return, self.cfg))

    def test_maze_box(self):
        self.assertEqual(self.box, (20, 90, 539, 579))

    def test_openings(self):
        self.assertEqual(len(self.openings), 4)
        for got, exp in zip([p[0] for p in self.openings], (290, 110, 310, 493)):
            self.assertAlmostEqual(got, exp, delta=3)

    def test_walls_and_corridors(self):
        self.assertEqual(self.g(self.grid, 206, 200), 1)
        self.assertEqual(self.g(self.grid, 120, 300), 0)

    def test_inflation(self):
        r, c = int(self.cfg["board"]["wall_inflation_px"]), int(self.cfg["board"]["grid_cell_px"])
        edge = 200 + _wall_band_px(self.cfg)
        self.assertEqual(self.g(self.grid, edge + r - c, 200), 1)
        self.assertEqual(self.g(self.grid, edge + r + c, 200), 0)

    def test_maze_and_return_are_separate(self):
        self.assertEqual(self.g(self.grid, 420, 55), 1)
        self.assertEqual(self.g(self.grid_return, 420, 55), 0)
        self.assertEqual(self.g(self.grid_return, 120, 300), 1)
        self.assertEqual(separation_ok(self.grid, self.grid_return, self.box, self.cfg), (True, True))

    def test_return_inflation_is_separate(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["board"]["return_inflation_px"] = 4
        g = build_occupancy_grid(self.img, cfg)
        gr = build_return_grid(self.img, cfg)
        self.assertEqual(grid_diff(g, self.grid), 0.0)                 # maze grid unchanged
        self.assertGreater(int((gr == 0).sum()), int((self.grid_return == 0).sum()))   # more free lane

    def test_connectivity(self):
        self.assertTrue(all_connected(self.grid, self.openings, self.cfg)[0])
        self.assertTrue(all_connected(self.grid_return, self.openings, self.cfg)[0])

    def test_black_floor_gives_same_map(self):
        g2 = build_occupancy_grid(synthetic_board(self.cfg, floor=(0, 0, 0)), self.cfg)
        self.assertLess(grid_diff(self.grid, g2), 0.005)

    def test_lane_is_not_cut_where_the_blue_line_is_not_seen(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["board"]["outer_wall_px"] = [[232, 22], [618, 22], [618, 639], [62, 639]]
        img = self.img.copy()
        img[(img == hsv_to_bgr(115, 230, 120)).all(axis=2)] = WHITE        # no blue at all
        self.assertFalse(all_connected(build_return_grid(img, self.cfg), self.openings, cfg)[0])
        self.assertTrue(all_connected(build_return_grid(img, cfg), self.openings, cfg)[0])

    def test_noise_speck_ignored(self):
        img = self.img.copy()
        img[300:303, 120:123] = hsv_to_bgr(0, 255, 220)
        self.assertEqual(self.g(build_occupancy_grid(img, self.cfg), 121, 301), 0)

    def test_errors(self):
        with self.assertRaises(ValueError):
            build_occupancy_grid(np.zeros((720, 1280, 3), np.uint8), self.cfg)
        with self.assertRaises(RuntimeError):
            build_occupancy_grid(np.full((661, 640, 3), 245, np.uint8), self.cfg)


class TestBoardDetection(unittest.TestCase):
    """Finding the board without ArUco in a (synthetic) camera frame, in any of 4 rotations."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = prepare_config(load_settings(), inflation=10)
        cls.cfg["board"].pop("outer_wall_px", None)          # this drawing has another outer wall
        cls.board = synthetic_board(cls.cfg)
        cls.ref_red = build_hsv_mask(cv2.cvtColor(cls.board, cv2.COLOR_BGR2HSV), cls.cfg["hsv_ranges"]["wall_inner_red"]) > 0

    def test_rectify_any_rotation(self):
        for k in range(4):
            with self.subTest(rotation=90 * k):
                frame = camera_view(self.board, rot90=k, seed=k)
                corners = outline_corners(frame, self.cfg)
                self.assertIsNotNone(corners)
                warped = warp(frame, homography_from_corners(frame, corners, self.cfg), self.cfg)
                red = build_hsv_mask(cv2.cvtColor(warped, cv2.COLOR_BGR2HSV), self.cfg["hsv_ranges"]["wall_inner_red"]) > 0
                iou = (red & self.ref_red).sum() / (red | self.ref_red).sum()
                self.assertGreater(iou, 0.80, f"red walls overlap only {iou:.0%}")
                self.assertEqual(len(find_openings(warped, self.cfg)), 4)

    def test_no_walls_gives_none(self):
        self.assertIsNone(outline_corners(np.full((720, 1280, 3), 200, np.uint8), self.cfg))


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="map_builder test with the camera and the real board (no ArUco)")
    ap.add_argument("--camera", type=int, default=None, help="camera index (default: camera.id)")
    ap.add_argument("--image", help="saved camera photo instead of the live camera")
    ap.add_argument("--config", help="path to settings.yaml")
    ap.add_argument("--inflation", type=int, default=None, help="override board.wall_inflation_px (maze)")
    ap.add_argument("--return-inflation", type=int, default=None, help="override board.return_inflation_px (return lane)")
    ap.add_argument("--openings", type=int, default=4, help="expected number of gaps in the red frame")
    ap.add_argument("--click", action="store_true", help="mark the 4 outer corners with the mouse")
    ap.add_argument("--aruco", action="store_true", help="board with the 4 ArUco: use vision/homography.py")
    ap.add_argument("--warped", help="image already rectified by the homography (640x661): test only map_builder")
    ap.add_argument("--no-return", action="store_true", help="skip the return-lane checks")
    ap.add_argument("--red-smin", type=int, default=None, help="override hsv_ranges.wall_inner_red.s_min")
    ap.add_argument("--blue-smin", type=int, default=None, help="override hsv_ranges.wall_outer_blue.s_min")
    ap.add_argument("--blue-smax", type=int, default=None, help="override hsv_ranges.wall_outer_blue.s_max")
    ap.add_argument("--no-window", action="store_true", help="do not open the result window")
    sys.exit(0 if run_hardware(ap.parse_args()) else 1)


if __name__ == "__main__":
    main()
