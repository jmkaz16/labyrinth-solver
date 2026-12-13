"""Board placement guide: run once at start-up (main.py INIT), before building the maps.

Shows the camera image with the centering/scale zone and verifies that:
  1. All 4 red maze corners are cleanly detected and within the camera margin.
  2. The 3-entrance FRONT side is automatically identified and mapped to the canvas top (-Y),
     regardless of the physical rotation (0-360 deg) of the board/platform under the camera.
  3. The camera height is NOT critical: the homography rescales the board, so any size between
     homography.guide_scale_min and guide_scale_max is fine while the whole board is in view.

    target_layout(config, frame_size)   -> centering & scale reference box in the camera image
    check_placement(frame, config)      -> dict with corners, errors, orientation and hints
    run_board_guide(cap, config)        -> True when the user confirms the placement (ENTER)

Run it alone (with the platform level):
    python solver/vision/board_guide.py              # camera id from settings.yaml
    python solver/vision/board_guide.py --camera 0
    python solver/vision/board_guide.py --image experiments/board_raw_xxx.png
Keys: ENTER/SPACE accept (only when ready), F accept anyway, R re-detect orientation, Q/ESC cancel.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402

SIDES = ("top", "right", "bottom", "left")      # clockwise, canvas sides of the red frame
ENTRANCE_SIDE = 0                               # the 3 entrances (FRONT) must end up at canvas top
DOOR_MM = 20.0                                  # maze door (gap in the red frame) width
SCALE_MIN, SCALE_MAX = 0.7, 1.3                 # default size range accepted (1 = guide_px_per_mm)
FRAME_MARGIN_PX = 5                             # the whole board must be at least this far inside the image
ORIENTATION_EVERY = 10                          # frames between orientation checks in the live loop


# --------------------------------------------------------------------------- geometry
def _rotate_rad(v: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotates 2D image vectors (x right, y down) by `angle_rad` clockwise."""
    v = np.asarray(v, dtype=np.float64)
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.column_stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c])


def _canvas_ppm(config: dict) -> float:
    b = config["board"]
    return np.ptp(np.asarray(b["aruco_dst_pts"], dtype=np.float64)[:, 0]) / float(b["width_mm"])


def _perimeter(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64)
    return float(np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum())


def _scale_range(config: dict) -> tuple[float, float]:
    h = config["homography"]
    return float(h.get("guide_scale_min", SCALE_MIN)), float(h.get("guide_scale_max", SCALE_MAX))


def board_scale(corners: np.ndarray, config: dict) -> float:
    """Board size in the image compared with guide_px_per_mm (1 = same, > 1 = camera closer)."""
    ppm = _perimeter(corners) / _perimeter(config["board"]["red_corner_dst_px"]) * _canvas_ppm(config)
    return ppm / float(config["homography"].get("guide_px_per_mm", 2.5))


def target_layout(
    config: dict,
    frame_size: tuple[int, int] = (1280, 720),
    detected_corners: np.ndarray | None = None,
) -> dict:
    """Target reference in the camera image:
    If `detected_corners` are given, the target box takes the board's current rotation angle and
    size (inside the accepted range), so the user only needs to center the board."""
    b, h = config["board"], config["homography"]
    outline = np.asarray(b["aruco_dst_pts"], dtype=np.float64)
    red = np.asarray(b["red_corner_dst_px"], dtype=np.float64)
    scale = float(h.get("guide_px_per_mm", 2.5)) / _canvas_ppm(config)
    centre_canvas = outline.mean(axis=0)
    centre_img = np.asarray(h.get("guide_center_px", [frame_size[0] / 2, frame_size[1] / 2]), dtype=np.float64)

    if detected_corners is not None:
        # Match target rotation to the board's actual angle in the camera view
        v_det = detected_corners[1] - detected_corners[0]
        v_can = red[1] - red[0]
        angle_rad = float(np.arctan2(v_det[1], v_det[0]) - np.arctan2(v_can[1], v_can[0]))
        scale *= float(np.clip(board_scale(detected_corners, config), *_scale_range(config)))
    else:
        angle_rad = float(h.get("corner_rotation", 0)) * (np.pi / 2.0)

    side_mid = (red + np.roll(red, -1, axis=0)) / 2         # top, right, bottom, left

    def to_img(p):
        return centre_img + scale * _rotate_rad(np.atleast_2d(p) - centre_canvas, angle_rad)

    return {
        "red": to_img(red).astype(np.float32),
        "board": to_img(outline).astype(np.float32),
        "entrances": to_img(side_mid[ENTRANCE_SIDE])[0],
        "exit": to_img(side_mid[(ENTRANCE_SIDE + 2) % 4])[0],
    }


def _side_profiles(warped: np.ndarray, config: dict) -> list[np.ndarray]:
    """For each red frame side (top, right, bottom, left): True where the wall band is red."""
    b = config["board"]
    red = hg._red_mask(warped, config) > 0
    (x0, y0), _, (x1, y1), _ = np.round(np.asarray(b["red_corner_dst_px"])).astype(int)
    band = max(3, int(round(float(b["wall_thickness_mm"]) * _canvas_ppm(config))))
    a, c = 2, band - 2
    return [red[y0 + a:y0 + c, x0 + band:x1 - band].any(axis=0),
            red[y0 + band:y1 - band, x1 - c:x1 - a].any(axis=1),
            red[y1 - c:y1 - a, x0 + band:x1 - band].any(axis=0),
            red[y0 + band:y1 - band, x0 + a:x0 + c].any(axis=1)]


def _count_doors(profile: np.ndarray, door_px: float) -> int:
    """Gaps in a side whose length looks like a maze door (glare or a hand gives longer gaps)."""
    p = cv2.morphologyEx(profile.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))[0] > 0
    gaps = np.flatnonzero(np.diff(np.r_[1, p.astype(int), 1]))
    lengths = gaps[1::2] - gaps[0::2]
    return int(((lengths >= 0.6 * door_px) & (lengths <= 1.6 * door_px)).sum())


def detect_orientation(frame: np.ndarray, H: np.ndarray, config: dict) -> dict:
    """Verifies that in the warped canvas, the 3 entrances sit at the top edge (ENTRANCE_SIDE = 0)."""
    profiles = _side_profiles(hg.warp_board(frame, H, config), config)
    door_px = DOOR_MM * _canvas_ppm(config)
    doors = np.array([_count_doors(p, door_px) for p in profiles])
    fr = np.array([p.mean() for p in profiles])
    order = np.argsort(-doors, kind="stable")
    if doors[order[0]] < 2 or doors[order[0]] == doors[order[1]]:
        return {"ok": None, "entrance_side": None, "doors": doors, "fractions": fr}
    m = int(order[0])
    return {"ok": m == ENTRANCE_SIDE, "entrance_side": SIDES[m], "doors": doors, "fractions": fr}


def board_in_view(H: np.ndarray, config: dict, frame_size: tuple[int, int]) -> bool:
    """True when the whole board outline (blue lane included) is inside the camera image."""
    outline = np.float32(config["board"]["aruco_dst_pts"])[None]
    p = cv2.perspectiveTransform(outline, np.linalg.inv(H))[0]
    limit = np.array(frame_size) - FRAME_MARGIN_PX
    return bool((p >= FRAME_MARGIN_PX).all() and (p <= limit).all())


def assess(corners: np.ndarray, target: np.ndarray, tol_px: float, scale: float,
           scale_range: tuple[float, float], in_view: bool = True) -> dict:
    """Compares detected corners with the target and the board size with the accepted range.
    A board partly out of the image is only a warning (a turned board can lose a lane corner).
    Returns errors and text hints."""
    corners, target = np.asarray(corners, np.float64), np.asarray(target, np.float64)
    err = np.linalg.norm(corners - target, axis=1)
    shift = target.mean(axis=0) - corners.mean(axis=0)          # how the board has to move
    size_ok = scale_range[0] <= scale <= scale_range[1]
    hints = []
    if scale < scale_range[0]:
        hints.append("board too small: LOWER the camera")
    elif scale > scale_range[1]:
        hints.append("board too big: RAISE the camera")
    elif not in_view:
        hints.append("board partly out of the image: center it or RAISE the camera")
    if abs(shift[0]) > tol_px / 2:
        hints.append(f"center board: move {'RIGHT' if shift[0] > 0 else 'LEFT'} {abs(shift[0]):.0f} px")
    if abs(shift[1]) > tol_px / 2:
        hints.append(f"center board: move {'DOWN' if shift[1] > 0 else 'UP'} {abs(shift[1]):.0f} px")
    return {"corner_error_px": err, "max_error_px": float(err.max()), "shift_px": shift,
            "scale": float(scale), "aligned": bool(err.max() <= tol_px and size_ok), "hints": hints}


def check_placement(frame: np.ndarray, config: dict, with_orientation: bool = True) -> dict:
    """One-frame check (frame already undistorted). Keys: found, corners, target, aligned,
    max_error_px, hints, orientation, ready."""
    try:
        H = hg.compute_homography(frame, config)
    except RuntimeError:
        target = target_layout(config, (frame.shape[1], frame.shape[0]), None)
        return {"found": False, "target": target, "aligned": False, "ready": False,
                "hints": ["red maze not found: is the whole board in view?"], "orientation": None}

    corners = hg.get_last_corners()
    target = target_layout(config, (frame.shape[1], frame.shape[0]), corners)
    res = {"found": True, "corners": corners, "target": target, "H": H}
    res.update(assess(corners, target["red"], float(config["homography"].get("guide_tolerance_px", 25)),
                      board_scale(corners, config), _scale_range(config),
                      board_in_view(H, config, (frame.shape[1], frame.shape[0]))))
    res["orientation"] = detect_orientation(frame, H, config) if with_orientation else None
    o = res["orientation"]
    if o is not None and o["ok"] is False:
        # Auto-realign homography if the initial orientation guess was off
        hg.reset_homography()
        res["hints"].insert(0, "Re-locking board orientation (3 entrances -> top)...")
    res["ready"] = res["aligned"] and (o is None or o["ok"] is not False)
    return res


# --------------------------------------------------------------------------- drawing / UI
def draw_guide(frame: np.ndarray, res: dict) -> np.ndarray:
    view = frame.copy()
    t = res["target"]
    ok_col, bad_col = (0, 200, 0), (0, 165, 255)
    col = ok_col if res.get("ready") else bad_col
    cv2.polylines(view, [t["board"].astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.polylines(view, [t["red"].astype(np.int32)], True, col, 2, cv2.LINE_AA)
    for name, p in (("EXIT", t["exit"]), ("3 ENTRANCES (FRONT)", t["entrances"])):
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(view, name, (int(p[0] - tw / 2), int(p[1] + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    if res.get("found"):
        for idx, (c, tg) in enumerate(zip(res["corners"], t["red"])):
            cv2.circle(view, tuple(int(v) for v in c), 7, (255, 0, 255), 2)
            cv2.putText(view, ("TL", "TR", "BR", "BL")[idx], tuple(int(v) + 8 for v in c),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            if np.linalg.norm(c - tg) > 3:
                cv2.arrowedLine(view, tuple(int(v) for v in c), tuple(int(v) for v in tg), (255, 0, 255), 2,
                                tipLength=0.2)
    lines = (["READY - press ENTER"] if res.get("ready") else []) + res["hints"]
    if res.get("found"):
        lines.append(f"max corner error {res['max_error_px']:.0f} px | size {res['scale']:.0%} | rot_shift={hg.get_orientation_shift()}")
    for i, s in enumerate(lines):
        cv2.putText(view, s, (15, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
        cv2.putText(view, s, (15, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col if i == 0 else (255, 255, 255), 2)
    return view


def run_board_guide(cap, config: dict, still: np.ndarray | None = None, window: str = "board guide") -> bool:
    """Live guide. Returns True when the user accepts (ENTER when ready, F to force), False on Q/ESC.
    `cap` = opened cv2.VideoCapture (ignored if `still` is given)."""
    hg.reset_homography()
    res, n = None, 0
    try:
        while True:
            if still is not None:
                frame = still.copy()
            else:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed")
                    return False
            frame = hg.apply_calibration(frame, config)
            last_o = res.get("orientation") if res else None
            due = n % ORIENTATION_EVERY == 0 or last_o is None or last_o["ok"] is not True
            res = check_placement(frame, config, with_orientation=due)
            if not due and res["found"]:
                res["orientation"] = last_o
            n += 1
            cv2.imshow(window, draw_guide(frame, res))
            key = cv2.waitKey(30 if still is not None else 1) & 0xFF
            if key in (13, 32) and res["ready"]:
                return True
            if key == ord("r"):
                hg.reset_homography()
            if key == ord("f"):
                print("Placement accepted without alignment")
                return True
            if key in (ord("q"), 27):
                return False
    finally:
        cv2.destroyWindow(window)
