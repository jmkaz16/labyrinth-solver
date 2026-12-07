"""Lens undistortion and board homography from the 4 red maze corners (no ArUco).

    apply_calibration(frame, config)       -> undistorted 1280x720 BGR frame
    compute_homography(frame, config)      -> 3x3 H (camera image -> rectified canvas)
    warp_board(frame, H, config)           -> rectified (661, 640, 3) canvas
    reset_homography()                     -> forget the tracked corners
    get_last_corners()                     -> last 4 corners found in the image (TL, TR, BR, BL)
    get_status()                           -> how the last H was obtained: 'tracked', 'full' or 'held'

How H is found:
  The plane is the top of the red maze walls. Its 4 points are the 4 OUTER
  corners of the red maze rectangle, whose canvas positions come from the STL
  (config board.red_corner_dst_px, clockwise from top-left). The canvas top is the platform
  FRONT: the side with the 3 entrances.

  1. Full search (first frame, or when tracking is lost):
     red mask (hsv_ranges.wall_inner_red) -> small opening -> connected
     components, dropping blobs smaller than homography.min_blob_ratio of the
     largest one (the red frame is split by the entrance/exit gaps, so all
     big pieces are kept), plus small pieces (>= SMALL_BLOB_RATIO) close to them (glare can
     break a wall into small pieces) -> convex hull of all of them -> each corner is the hull point
     furthest along its diagonal (min x+y = image top-left, max x-y = top-right, ...), so a
     piece of red frame missing by glare only moves a corner a little and step 3 fixes it.
     Clockwise from the image top-left, then shifted by homography.corner_rotation (0-3)
     in case the camera is mounted rotated.
  2. Tracking (camera on a tripod, the board tilts and moves in the image):
     each corner is searched only inside a window of homography.search_window_px
     around its last position; the corner is the mean of the 5 red pixels that
     lie furthest from the board centre in that corner's direction. If a corner
     is missing, a full search is done and each new corner is matched to the
     nearest previous one. If that also fails, the last H is returned.
  3. Edge refinement (always, after 1 or 2): along each side of the quadrilateral, the
     outermost red pixel is searched across the side at EDGE_SAMPLES points; a robust line is
     fitted to each side and each corner is the crossing of its two lines. A corner hidden by
     a hand, or a door gap, only removes some samples, so the corner is still right.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import DEFAULT_SETTINGS_PATH, build_hsv_mask, load_config  # noqa: E402

MIN_QUAD_AREA_RATIO = 0.5               # corner quadrilateral must cover this much of the red hull
SMALL_BLOB_RATIO = 0.01                 # smaller red pieces are kept if they are close to the big ones
SMALL_BLOB_MAX_DIST = 0.2               # ... closer than this * sqrt(hull area) to the big pieces
EXTREME_PIXELS = 5                      # red pixels averaged to place a tracked corner
MIN_WINDOW_PIXELS = 20                  # fewer red pixels than this in a window = corner lost
EDGE_SAMPLES = 60                       # points per side for the edge refinement
EDGE_SEARCH_PX = 15                     # search distance across the side (camera px)
MIN_EDGE_POINTS = 12                    # fewer points on a side = no refinement for this frame

LAST_H: np.ndarray | None = None
_last_corners: np.ndarray | None = None
_status = "none"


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


def find_red_corners(frame: np.ndarray, config: dict) -> np.ndarray | None:
    """Full-image search of the 4 outer corners of the red maze rectangle.
    Returns a (4, 2) float32 array ordered like board.red_corner_dst_px, or None."""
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
    h = hull.reshape(-1, 2).astype(np.float64)
    s, d = h[:, 0] + h[:, 1], h[:, 0] - h[:, 1]
    quad = np.float32([h[np.argmin(s)], h[np.argmax(d)], h[np.argmax(s)], h[np.argmin(d)]])  # TL TR BR BL
    if len({tuple(p) for p in quad}) < 4 or             cv2.contourArea(quad) < MIN_QUAD_AREA_RATIO * cv2.contourArea(hull):
        return None
    return np.roll(quad, -int(hcfg["corner_rotation"]), axis=0)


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
    outward /= np.linalg.norm(outward)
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


# --------------------------------------------------------------------------- API
def reset_homography() -> None:
    """Forgets the tracked corners and the last H (next call does a full search)."""
    global LAST_H, _last_corners, _status
    LAST_H = None
    _last_corners = None
    _status = "none"


def get_last_corners() -> np.ndarray | None:
    """Last 4 red corners found in the camera image (TL, TR, BR, BL), or None."""
    return None if _last_corners is None else _last_corners.copy()


def get_status() -> str:
    """'tracked' (window search), 'full' (whole-image search), 'held' (corners lost, last H reused)."""
    return _status


def compute_homography(frame: np.ndarray, config: dict) -> np.ndarray:
    """Finds the 4 red maze corners and returns the 3x3 float64 perspective matrix H."""
    global LAST_H, _last_corners, _status
    dst = np.array(config["board"]["red_corner_dst_px"], dtype=np.float32)
    corners = None

    if _last_corners is not None:
        mask = _red_mask(frame, config)
        window = int(config["homography"]["search_window_px"])
        tracked = [_track_corner(mask, _last_corners, i, window) for i in range(4)]
        if all(p is not None for p in tracked):
            corners = np.float32(tracked)
            status = "tracked"

    if corners is None:
        mask = None
        found = find_red_corners(frame, config)
        if found is not None and _last_corners is not None:
            # keep the same corner identity as before (nearest previous corner)
            found = np.float32([found[np.argmin(np.linalg.norm(found - p, axis=1))] for p in _last_corners])
        corners = found
        status = "full"

    if corners is not None:
        corners = refine_corners(mask if mask is not None else _red_mask(frame, config), corners)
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
