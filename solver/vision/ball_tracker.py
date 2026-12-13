"""Marble tracking on the rectified canvas (docs/architecture.md, "Dynamic Ball Tracking").

    track_ball(warped_frame, valid_mask, config, t=None) -> (found, (xc, yc), (vx, vy))
    default_valid_mask(config)                          -> board outline region (bool, canvas size)
    reset_tracker()                                     -> forget the track (new game)
    get_debug()                                         -> last mask, candidates and raw position

Runs at the control rate (30 Hz) in WAIT_START and PLAYING, after warp_board().

1. Detection (colour + shape): HSV mask hsv_ranges.ball_green inside valid_mask -> open/close
   The marble is told apart by its hue and saturation; its brightness (V) drops a lot in the
   shadow of a wall or a hand, so the V minimum is lowered to tracker.shadow_v_min (60) whatever
   colors_tuner saved (the floor and the walls in shadow stay grey or red, never green).
   -> external contours. For each contour, the smallest circle around its convex hull is the
   marble outline: a glossy marble loses green pixels where it shines (inside or on its edge),
   and a marble against a wall loses the hidden part, but the visible edge still gives the
   right circle while most of the marble is seen (a wall hides at most ~5 mm of it). A contour is a candidate if
     - that circle radius is ball_radius_px within +-tracker.radius_tolerance,
     - the convex hull fills >= tracker.min_hull_fill of the circle (a pixelated triangle
       fills up to ~0.46, a marble with 40 % hidden ~0.58, a full disc 1.0),
     - its area is >= tracker.min_area_ratio of pi * ball_radius_px^2.
   The centre is the sub-pixel centre of that circle.
2. Choice: while tracking, the candidate closest to the predicted position (and not further
   than tracker.max_jump_px); otherwise the biggest, roundest one.
3. Parallax: the homography plane is the top of the red walls, the marble centre is
   (wall_height_mm - ball_diameter_mm / 2) below it, so the camera sees it shifted towards the
   point under the camera (nadir). The camera height above the plane is estimated from H and
   the focal length, and the position is pushed back outwards from the nadir. Off when
   tracker.parallax_correction is false or there is no homography yet.
4. Filter: alpha-beta filter (tracker.alpha, tracker.beta) on position and velocity. After
   tracker.max_lost_frames frames without the marble the track is dropped.

Contract: when the marble is not found, returns (False, (0.0, 0.0), (0.0, 0.0)).
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from utils import build_hsv_mask
from vision import homography as hg

DEFAULTS = {
    "radius_tolerance": 0.25,     # fitted circle radius = ball_radius_px +- 25 %
    "min_hull_fill": 0.55,        # hull area / circle area (triangle <= 0.46, 40 % hidden 0.58)
    "min_area_ratio": 0.15,       # green area >= 15 % of pi r^2 (big highlights remove a lot)
    "max_jump_px": 120.0,         # max distance from the prediction to keep the same track
    "max_lost_frames": 10,
    "alpha": 0.7,                 # position gain of the alpha-beta filter
    "beta": 0.25,                 # velocity gain
    "parallax_correction": True,
    "shadow_v_min": 60,           # lowest V accepted for the marble (in shadow), see 1.
    "wall_height_mm": 20.0,       # homography plane = top of the red walls
    "ball_diameter_mm": 16.0,
}

_state = {"pos": None, "vel": np.zeros(2), "t": None, "lost": 0}
_debug: dict = {}


def _cfg(config: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(config.get("tracker", {}) or {})
    return out


def reset_tracker() -> None:
    """Forgets the current track (call it when a new game starts)."""
    _state.update(pos=None, vel=np.zeros(2), t=None, lost=0)


def get_debug() -> dict:
    """Last frame details: 'mask', 'candidates' [(x, y, radius, hull_fill)], 'raw_px', 'measured_px'."""
    return _debug


def default_valid_mask(config: dict) -> np.ndarray:
    """True inside the board outline (board.aruco_dst_pts), the area the marble can be in."""
    b = config["board"]
    mask = np.zeros((int(b["canvas_height"]), int(b["canvas_width"])), dtype=bool)
    pts = np.asarray(b["aruco_dst_pts"], dtype=float)
    (x0, y0), (x1, y1) = np.round(pts.min(axis=0)).astype(int), np.round(pts.max(axis=0)).astype(int)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask


# --------------------------------------------------------------------------- detection
def find_candidates(warped_frame: np.ndarray, valid_mask: np.ndarray | None, config: dict) -> list[tuple]:
    """Marble-like green blobs: list of (x, y, radius, hull_fill), best first."""
    tc = _cfg(config)
    r = float(config["board"]["ball_radius_px"])
    hsv = cv2.cvtColor(warped_frame, cv2.COLOR_BGR2HSV)
    green = dict(config["hsv_ranges"]["ball_green"])
    green["v_min"] = min(int(green["v_min"]), int(tc["shadow_v_min"]))
    mask = build_hsv_mask(hsv, green)
    if valid_mask is not None:
        mask[~valid_mask.astype(bool)] = 0
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))   # fill the highlight
    _debug["mask"] = mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < tc["min_area_ratio"] * np.pi * r * r:
            continue
        hull = cv2.convexHull(c)
        (x, y), radius = cv2.minEnclosingCircle(hull)
        if abs(radius / r - 1) > tc["radius_tolerance"]:
            continue
        fill = cv2.contourArea(hull) / (np.pi * radius * radius)
        if fill < tc["min_hull_fill"]:
            continue
        out.append((float(x), float(y), float(radius), float(fill)))
    out.sort(key=lambda c: abs(c[2] / r - 1) - c[3])                # right size and full first
    _debug["candidates"] = out
    return out


# --------------------------------------------------------------------------- parallax
def camera_geometry(config: dict) -> tuple[np.ndarray, float] | None:
    """(nadir in canvas px, camera height above the homography plane in mm), from the last H,
    the last red corners and the focal length. None if there is no homography yet."""
    H, corners = hg.LAST_H, hg.get_last_corners()
    cam = config.get("camera", {})
    if H is None or corners is None or not cam.get("camera_matrix"):
        return None
    K = np.asarray(cam["camera_matrix"], dtype=float)
    f = (K[0, 0] + K[1, 1]) / 2
    b = config["board"]
    dst = np.asarray(b["red_corner_dst_px"], dtype=float)
    canvas_ppm = np.ptp(np.asarray(b["aruco_dst_pts"], dtype=float)[:, 0]) / float(b["width_mm"])
    side_mm = np.linalg.norm(np.roll(dst, -1, axis=0) - dst, axis=1) / canvas_ppm
    side_img = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    height_mm = f * float(np.mean(side_mm / side_img))
    nadir = cv2.perspectiveTransform(np.float64([[[K[0, 2], K[1, 2]]]]), H)[0, 0]
    return nadir, height_mm


def correct_parallax(p: np.ndarray, nadir: np.ndarray, height_mm: float, depth_mm: float) -> np.ndarray:
    """A point depth_mm below the plane, seen by a camera height_mm above it, appears at
    nadir + (p_true - nadir) * height / (height + depth). This undoes it."""
    return nadir + (np.asarray(p, dtype=float) - nadir) * (height_mm + depth_mm) / height_mm


def apparent_px(pos: tuple[float, float], config: dict) -> tuple[float, float]:
    """Where the marble is SEEN in the canvas image: the parallax correction undone. Only for
    drawing; the control uses the corrected position returned by track_ball."""
    tc = _cfg(config)
    geo = camera_geometry(config) if tc["parallax_correction"] else None
    if geo is None:
        return float(pos[0]), float(pos[1])
    nadir, height_mm = geo
    depth = float(tc["wall_height_mm"]) - float(tc["ball_diameter_mm"]) / 2
    x, y = nadir + (np.asarray(pos, dtype=float) - nadir) * height_mm / (height_mm + depth)
    return float(x), float(y)


# --------------------------------------------------------------------------- API
def track_ball(
    warped_frame: np.ndarray,
    valid_mask: np.ndarray | None,
    config: dict,
    t: float | None = None,
) -> tuple[bool, tuple[float, float], tuple[float, float]]:
    """
    Returns:
        found: True if a valid circular marble contour is detected.
        pos_px: Sub-pixel centroid (xc, yc) in canvas pixels ((0.0, 0.0) if not found).
        vel_px_s: Filtered velocity (vx, vy) in px/s ((0.0, 0.0) if not found).
    `t` = frame time in seconds (default: time.monotonic()); tests pass it explicitly.
    """
    tc = _cfg(config)
    t = time.monotonic() if t is None else float(t)
    if valid_mask is None:
        valid_mask = default_valid_mask(config)
    cands = find_candidates(warped_frame, valid_mask, config)

    pred = None
    if _state["pos"] is not None:
        dt = max(1e-3, t - _state["t"])
        pred = _state["pos"] + _state["vel"] * dt

    meas = None
    if cands:
        pts = np.array([[c[0], c[1]] for c in cands])
        if pred is not None:
            d = np.linalg.norm(pts - pred, axis=1)
            i = int(np.argmin(d))
            if d[i] <= tc["max_jump_px"]:
                meas = pts[i]
        else:
            meas = pts[0]
    _debug["raw_px"] = None if meas is None else tuple(meas)

    if meas is not None and tc["parallax_correction"]:
        geo = camera_geometry(config)
        if geo is not None:
            depth = float(tc["wall_height_mm"]) - float(tc["ball_diameter_mm"]) / 2
            meas = correct_parallax(meas, geo[0], geo[1], depth)
    _debug["measured_px"] = None if meas is None else tuple(meas)

    if meas is None:
        _state["lost"] += 1
        if _state["lost"] > tc["max_lost_frames"]:
            reset_tracker()
        return False, (0.0, 0.0), (0.0, 0.0)

    if _state["pos"] is None:
        _state.update(pos=np.asarray(meas, dtype=float), vel=np.zeros(2))
    else:
        dt = max(1e-3, t - _state["t"])
        r = meas - pred
        _state["pos"] = pred + tc["alpha"] * r
        _state["vel"] = _state["vel"] + tc["beta"] * r / dt
    _state.update(t=t, lost=0)
    x, y = _state["pos"]
    vx, vy = _state["vel"]
    return True, (float(x), float(y)), (float(vx), float(vy))
