"""Lens undistortion and board homography from the 4 red maze corners (no ArUco).

    apply_calibration(frame, config)       -> undistorted 1280x720 BGR frame
    compute_homography(frame, config)      -> 3x3 H (camera image -> rectified canvas)
    warp_board(frame, H, config)           -> rectified (661, 640, 3) canvas
    reset_homography()                     -> forget the tracked corners & detected orientation
    get_last_corners()                     -> last 4 corners found in the image (TL, TR, BR, BL)
    get_status()                           -> how the last H was obtained: 'tracked', 'full' or 'held'
    get_orientation_shift()                -> 0..3 quarter-turns applied so 3 entrances are at canvas top

Orientation invariance:
  The board can be placed at any rotation (0-360 deg) under the camera.
  1. Full search fits an oriented minimum-area bounding box (cv2.minAreaRect) to the red
     frame hull so corners are found at any angle, then refines them via edge line intersections.
  2. On the first valid frame, the warped red frame is inspected for door-sized gaps (~20 mm);
     the side with the 3 entrances (FRONT) is automatically mapped to the canvas top edge (-Y).
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import DEFAULT_SETTINGS_PATH, build_hsv_mask, load_config  # noqa: E402

MIN_QUAD_AREA_RATIO = 0.5               # corner quadrilateral must cover this much of the red hull
SIDE_TOL = 0.15                 # max difference of the quad sides with the board proportions
SMALL_BLOB_RATIO = 0.01                 # smaller red pieces are kept if they are close to the big ones
SMALL_BLOB_MAX_DIST = 0.2               # ... closer than this * sqrt(hull area) to the big pieces
EXTREME_PIXELS = 5                      # red pixels averaged to place a tracked corner
MIN_WINDOW_PIXELS = 20                  # fewer red pixels than this in a window = corner lost
EDGE_SAMPLES = 60                       # points per side for the edge refinement
EDGE_SEARCH_PX = 15                     # search distance across the side (camera px)
MIN_EDGE_POINTS = 12                    # fewer points on a side = no refinement for this frame
ORIENTATION_VOTES = 5                   # frames in a row with the 3 entrances on top to trust it
DOOR_MM = 20.0                          # maze door (gap in the red frame) width

LAST_H: np.ndarray | None = None
_last_corners: np.ndarray | None = None
_status = "none"
_orientation_shift: int | None = None
_orientation_votes = 0           # consecutive frames that confirm the orientation


# --------------------------------------------------------------------------- lens
_undistort_maps = {}   # (matrix, coeffs, size) -> remap tables, built once


def apply_calibration(frame: np.ndarray, config: dict) -> np.ndarray:
    """Returns the undistorted 1280x720 BGR frame using camera_matrix and dist_coeffs from config.
    Same result as cv2.undistort, but the remap tables are computed only once (about 4 ms per
    frame instead of 20 ms)."""
    cam_cfg = config.get("camera", {})
    mtx = cam_cfg.get("camera_matrix", [])
    dist = cam_cfg.get("dist_coeffs", [])
    if not mtx or not dist:
        return frame
    h, w = frame.shape[:2]
    key = (str(mtx), str(dist), w, h)
    maps = _undistort_maps.get(key)
    if maps is None:
        m = np.array(mtx, dtype=np.float64)
        maps = cv2.initUndistortRectifyMap(m, np.array(dist, dtype=np.float64), None, m, (w, h), cv2.CV_16SC2)
        _undistort_maps.clear()
        _undistort_maps[key] = maps
    return cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- helpers
def _red_mask(frame: np.ndarray, config: dict) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = build_hsv_mask(hsv, config["hsv_ranges"]["wall_inner_red"])
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _order_box_cw(pts: np.ndarray) -> np.ndarray:
    """Orders 4 rectangle corners clockwise starting from the image top-leftmost corner."""
    pts = np.asarray(pts, dtype=np.float32)
    centre = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0])
    cw = pts[np.argsort(angles)]  # image coords: y down -> increasing angle is clockwise
    start = int(np.argmin(cw[:, 0] + cw[:, 1]))
    return np.roll(cw, -start, axis=0)


def find_red_corners(frame: np.ndarray, config: dict) -> np.ndarray | None:
    """Full-image search of the 4 outer corners of the red maze rectangle at any rotation (0-360 deg).
    Returns a (4, 2) float32 array in clockwise order, or None."""
    hcfg = config["homography"]
    mask = _red_mask(frame, config)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + np.flatnonzero(areas >= float(hcfg["min_blob_ratio"]) * areas.max())
    ys, xs = np.nonzero(np.isin(labels, big))
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    small = 1 + np.flatnonzero((areas >= SMALL_BLOB_RATIO * areas.max()) &
                               (areas < float(hcfg["min_blob_ratio"]) * areas.max()))
    max_dist = SMALL_BLOB_MAX_DIST * np.sqrt(cv2.contourArea(hull))
    near = [i for i in small
            if cv2.pointPolygonTest(hull, tuple(float(v) for v in centroids[i]), True) > -max_dist]
    if near:
        ys, xs = np.nonzero(np.isin(labels, np.r_[big, near]))
        hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))

    # Oriented bounding rectangle works for arbitrary board angles (0-360 deg)
    rect = cv2.minAreaRect(hull)
    box = cv2.boxPoints(rect)
    quad = _order_box_cw(box)

    if len({tuple(np.round(p, 1)) for p in quad}) < 4 or \
            cv2.contourArea(hull) < MIN_QUAD_AREA_RATIO * cv2.contourArea(quad):
        return None
    return quad


def _track_corner(mask: np.ndarray, corners: np.ndarray, i: int, window: int) -> np.ndarray | None:
    """Corner i searched in a window around its last position (see module docstring)."""
    cx, cy = corners[i]
    h, w = mask.shape
    x0, y0 = max(0, int(cx) - window), max(0, int(cy) - window)
    x1, y1 = min(w, int(cx) + window), min(h, int(cy) + window)
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if len(xs) < MIN_WINDOW_PIXELS:
        return None
    outward = corners[i] - corners.mean(axis=0)
    norm = np.linalg.norm(outward)
    if norm < 1e-6:
        return None
    outward /= norm
    furthest = np.argsort(xs * outward[0] + ys * outward[1])[-EXTREME_PIXELS:]
    return np.float32([xs[furthest].mean() + x0, ys[furthest].mean() + y0])


def _side_points(mask: np.ndarray, a: np.ndarray, b: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Outer edge points of the red frame along side a-b: at each sample, the outermost red
    pixel within EDGE_SEARCH_PX across the side."""
    h, w = mask.shape
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1:
        return np.empty((0, 2), dtype=np.float32)
    u = d / length
    n = np.array([-u[1], u[0]])
    if np.dot(n, (a + b) / 2 - centre) < 0:             # normal pointing out of the board
        n = -n
    offs = np.arange(-EDGE_SEARCH_PX, EDGE_SEARCH_PX + 1)
    base = a + np.outer(np.linspace(0.08, 0.92, EDGE_SAMPLES), d)   # away from the corners
    q = np.rint(base[:, None, :] + offs[None, :, None] * n).astype(int)  # (samples, offsets, 2)
    ok = (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
    red = np.zeros(ok.shape, dtype=bool)
    red[ok] = mask[q[..., 1][ok], q[..., 0][ok]] > 0
    has = red.any(axis=1)
    last = red.shape[1] - 1 - np.argmax(red[:, ::-1], axis=1)       # outermost red offset
    pts = base[has] + offs[last[has], None] * n
    return pts.astype(np.float32).reshape(-1, 2)


def refine_corners(mask: np.ndarray, corners: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Corners as crossings of robust lines fitted to the outer edges of the red frame.
    Returns the input corners if a side has too few edge points."""
    c = np.asarray(corners, dtype=np.float64)
    for _ in range(iterations):
        centre = c.mean(axis=0)
        lines = []
        for i in range(4):
            pts = _side_points(mask, c[i], c[(i + 1) % 4], centre)
            if len(pts) < MIN_EDGE_POINTS:
                return np.asarray(corners, dtype=np.float32)
            vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append((np.array([x0, y0]), np.array([vx, vy])))
        new = []
        for i in range(4):                              # corner i = side i-1 x side i
            (p1, d1), (p2, d2) = lines[i - 1], lines[i]
            A = np.column_stack([d1, -d2])
            if abs(np.linalg.det(A)) < 1e-6:
                return np.asarray(corners, dtype=np.float32)
            s1, _ = np.linalg.solve(A, p2 - p1)
            new.append(p1 + s1 * d1)
        c = np.array(new)
    return c.astype(np.float32)


def _count_doors(frame: np.ndarray, corners: np.ndarray, config: dict) -> np.ndarray:
    """Door-sized gaps on each side of the red frame: [top, right, bottom, left]."""
    b = config["board"]
    dst = np.array(b["red_corner_dst_px"], dtype=np.float32)
    H_tmp = cv2.getPerspectiveTransform(corners, dst).astype(np.float64)
    warped = warp_board(frame, H_tmp, config)

    red = _red_mask(warped, config) > 0
    (x0, y0), _, (x1, y1), _ = np.round(dst).astype(int)
    ppm = np.ptp(np.asarray(b["aruco_dst_pts"], dtype=np.float64)[:, 0]) / float(b["width_mm"])
    band = max(3, int(round(float(b["wall_thickness_mm"]) * ppm)))
    a, c = 2, band - 2
    profiles = [
        red[y0 + a:y0 + c, x0 + band:x1 - band].any(axis=0),
        red[y0 + band:y1 - band, x1 - c:x1 - a].any(axis=1),
        red[y1 - c:y1 - a, x0 + band:x1 - band].any(axis=0),
        red[y0 + band:y1 - band, x0 + a:x0 + c].any(axis=1),
    ]
    door_px = DOOR_MM * ppm
    doors = []
    for prof in profiles:
        p = cv2.morphologyEx(prof.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))[0] > 0
        gaps = np.flatnonzero(np.diff(np.r_[1, p.astype(int), 1]))
        lengths = gaps[1::2] - gaps[0::2]
        doors.append(int(((lengths >= 0.6 * door_px) & (lengths <= 1.6 * door_px)).sum()))

    return np.array(doors)


def _detect_entrance_side(frame: np.ndarray, corners: np.ndarray, config: dict) -> int | None:
    """Which side (0=top, 1=right, 2=bottom, 3=left) has the 3 entrances (most door-sized gaps).
    Returns None if ambiguous."""
    doors_arr = _count_doors(frame, corners, config)
    order = np.argsort(-doors_arr, kind="stable")
    if doors_arr[order[0]] < 2 or doors_arr[order[0]] == doors_arr[order[1]]:
        return None
    return int(order[0])


def quad_is_board(quad: np.ndarray, config: dict) -> bool:
    """True if the 4 corners can be the red maze square seen from above: opposite sides alike and
    the proportions of the board (in either direction). Rejects a quad built with part of the
    walls missing (glare, exposure still settling), which would then be tracked for ever."""
    q = np.asarray(quad, dtype=np.float64)
    dst = np.asarray(config["board"]["red_corner_dst_px"], dtype=np.float64)
    a, b, c, d = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    if min(a, b, c, d) < 1.0 or max(a / c, c / a, b / d, d / b) > 1.0 + SIDE_TOL:
        return False
    w, h = np.linalg.norm(dst[1] - dst[0]), np.linalg.norm(dst[2] - dst[1])
    ratio = (a + c) / (b + d)
    return any(abs(ratio / r - 1.0) <= SIDE_TOL for r in (w / h, h / w))


# --------------------------------------------------------------------------- API
def reset_homography() -> None:
    """Forgets the tracked corners, orientation shift and last H (next call does a full search)."""
    global LAST_H, _last_corners, _status, _orientation_shift, _orientation_votes
    LAST_H = None
    _last_corners = None
    _status = "none"
    _orientation_shift = None
    _orientation_votes = 0


def get_last_corners() -> np.ndarray | None:
    """Last 4 red corners found in the camera image (TL, TR, BR, BL in canonical board coords), or None."""
    return None if _last_corners is None else _last_corners.copy()


def get_status() -> str:
    """'tracked' (window search), 'full' (whole-image search), 'held' (corners lost, last H reused)."""
    return _status


def get_orientation_shift() -> int:
    """Quarter-turns (0..3) applied to place the 3-entrance FRONT edge at the canvas top."""
    return 0 if _orientation_shift is None else _orientation_shift


def orientation_confirmed() -> bool:
    """True once the 3 entrances have been seen on top ORIENTATION_VOTES frames in a row."""
    return _orientation_votes >= ORIENTATION_VOTES


def set_orientation_shift(shift: int) -> None:
    """Manually overrides the quarter-turn shift (0..3) and resets tracked corners."""
    global _orientation_shift, _orientation_votes, _last_corners, LAST_H
    _orientation_shift = int(shift) % 4
    _orientation_votes = ORIENTATION_VOTES
    _last_corners = None
    LAST_H = None


def compute_homography(frame: np.ndarray, config: dict) -> np.ndarray:
    """Finds the 4 red maze corners and returns the 3x3 float64 perspective matrix H.
    Automatically detects board orientation (3 entrances -> canvas top) regardless of camera angle."""
    global LAST_H, _last_corners, _status, _orientation_shift, _orientation_votes
    dst = np.array(config["board"]["red_corner_dst_px"], dtype=np.float32)
    mask = _red_mask(frame, config)
    corners = None

    if _last_corners is not None:
        window = int(config["homography"]["search_window_px"])
        tracked = [_track_corner(mask, _last_corners, i, window) for i in range(4)]
        if all(p is not None for p in tracked) and quad_is_board(np.float32(tracked), config):
            corners = np.float32(tracked)
            status = "tracked"

    if corners is None:
        found = find_red_corners(frame, config)
        if found is not None:
            found = refine_corners(mask, found)
            if not quad_is_board(found, config):
                found = None
        if found is not None:
            if _last_corners is not None:
                # Keep the exact corner identity established earlier (nearest previous corner)
                found = np.float32([found[np.argmin(np.linalg.norm(found - p, axis=1))] for p in _last_corners])
            else:
                # First detection: auto-orient so the side with 3 entrances becomes canvas top (index 0)
                if _orientation_shift is None:
                    detected_side = _detect_entrance_side(frame, found, config)
                    if detected_side is not None:
                        _orientation_shift = detected_side
                    else:
                        _orientation_shift = int(config["homography"].get("corner_rotation", 0)) % 4
                found = np.roll(found, -_orientation_shift, axis=0)
        corners = found
        status = "full"

    if corners is not None and status == "tracked":
        corners = refine_corners(mask, corners)

    if corners is not None and _orientation_votes < ORIENTATION_VOTES:
        # A single bad frame (camera exposure settling) can look upside down. The orientation is
        # provisional until the 3 entrances are seen on top several frames in a row.
        doors = _count_doors(frame, corners, config)
        side = int(np.argmax(doors))
        if doors[side] == 3 and np.sort(doors)[-2] <= 1:
            if side != 0:
                corners = np.roll(corners, -side, axis=0)
                _orientation_shift = (_orientation_shift + side) % 4
                _orientation_votes = 0
            _orientation_votes += 1
        else:
            _orientation_votes = 0

    if corners is not None and len({tuple(np.round(c, 1)) for c in corners}) == 4:
        _last_corners = corners
        _status = status
        LAST_H = cv2.getPerspectiveTransform(corners, dst).astype(np.float64)
        return LAST_H

    _status = "held"
    if LAST_H is not None:
        return LAST_H
    raise RuntimeError(
        "Red maze corners not found. Check hsv_ranges.wall_inner_red, lighting and that the "
        "whole red rectangle is inside the image."
    )


def warp_board(frame: np.ndarray, H: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Returns the rectified top-down BGR image of shape (canvas_height, canvas_width, 3)."""
    cfg = config if config is not None else load_config(DEFAULT_SETTINGS_PATH)
    board_cfg = cfg["board"]
    return cv2.warpPerspective(frame, H, (int(board_cfg["canvas_width"]), int(board_cfg["canvas_height"])))