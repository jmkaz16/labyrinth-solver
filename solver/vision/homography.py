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
     big pieces are kept) -> convex hull of all of them -> approxPolyDP to 4
     vertices -> clockwise order starting at the corner closest to the image
     top-left, then rotated by homography.corner_rotation (0-3) in case the
     camera is mounted rotated.
  2. Tracking (camera on a tripod, the board tilts and moves in the image):
     each corner is searched only inside a window of homography.search_window_px
     around its last position; the corner is the mean of the 5 red pixels that
     lie furthest from the board centre in that corner's direction. If a corner
     is missing, a full search is done and each new corner is matched to the
     nearest previous one. If that also fails, the last H is returned.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import DEFAULT_SETTINGS_PATH, build_hsv_mask, load_config  # noqa: E402

APPROX_EPS = (0.01, 0.02, 0.03, 0.05)   # approxPolyDP tolerance, as a fraction of the hull perimeter
EXTREME_PIXELS = 5                      # red pixels averaged to place a tracked corner
MIN_WINDOW_PIXELS = 20                  # fewer red pixels than this in a window = corner lost

LAST_H: np.ndarray | None = None
_last_corners: np.ndarray | None = None
_status = "none"


# --------------------------------------------------------------------------- lens
def apply_calibration(frame: np.ndarray, config: dict) -> np.ndarray:
    """Returns the undistorted 1280x720 BGR frame using camera_matrix and dist_coeffs from config."""
    cam_cfg = config.get("camera", {})
    mtx = cam_cfg.get("camera_matrix", [])
    dist = cam_cfg.get("dist_coeffs", [])
    if not mtx or not dist:
        return frame
    return cv2.undistort(frame, np.array(mtx, dtype=np.float64), np.array(dist, dtype=np.float64))


# --------------------------------------------------------------------------- helpers
def _red_mask(frame: np.ndarray, config: dict) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = build_hsv_mask(hsv, config["hsv_ranges"]["wall_inner_red"])
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _order_clockwise(pts: np.ndarray, rotation: int) -> np.ndarray:
    """Clockwise order (angle around the centre), starting at the point closest to the image
    top-left, then shifted by `rotation` positions."""
    pts = np.asarray(pts, dtype=np.float32)
    centre = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))]
    start = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -(start + rotation), axis=0)


def find_red_corners(frame: np.ndarray, config: dict) -> np.ndarray | None:
    """Full-image search of the 4 outer corners of the red maze rectangle.
    Returns a (4, 2) float32 array ordered like board.red_corner_dst_px, or None."""
    hcfg = config["homography"]
    mask = _red_mask(frame, config)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + np.flatnonzero(areas >= float(hcfg["min_blob_ratio"]) * areas.max())
    ys, xs = np.nonzero(np.isin(labels, big))
    hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))
    for eps in APPROX_EPS:
        poly = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(poly) == 4:
            return _order_clockwise(poly.reshape(4, 2), int(hcfg["corner_rotation"]))
    return None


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
        found = find_red_corners(frame, config)
        if found is not None and _last_corners is not None:
            # keep the same corner identity as before (nearest previous corner)
            found = np.float32([found[np.argmin(np.linalg.norm(found - p, axis=1))] for p in _last_corners])
        corners = found
        status = "full"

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
