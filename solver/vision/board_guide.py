"""Board placement guide: run once at start-up (main.py INIT), before building the maps.

Shows the camera image with the place where the board has to be (target) and tells how to move
it until the 4 red maze corners sit on the target and the board has the right orientation.

    target_layout(config, frame_size)   -> where the red rectangle and the board outline should be
    check_placement(frame, config)      -> dict with corners, errors, orientation and hints
    run_board_guide(cap, config)        -> True when the user confirms the placement (ENTER)

Target (config homography.guide_*): the whole board centred on guide_center_px at
guide_px_per_mm, drawn with the orientation given by homography.corner_rotation.

Orientation: the 4 red corners alone cannot tell a board turned 180 deg. After warping, the side
of the red frame with the 3 entrances (most door-sized gaps) must be the canvas top (the platform
FRONT, see board.red_corner_dst_px); the side
where it is found says how much the board is turned.

Run it alone (with the platform level):
    python solver/vision/board_guide.py              # camera id from settings.yaml
    python solver/vision/board_guide.py --camera 0
    python solver/vision/board_guide.py --image experiments/board_raw_xxx.png
Keys: ENTER/SPACE accept (only when aligned), F accept anyway, Q/ESC cancel.
"""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402

SIDES = ("top", "right", "bottom", "left")      # clockwise, canvas sides of the red frame
ENTRANCE_SIDE = 0                               # the 3 entrances (FRONT) are at the canvas top
DOOR_MM = 20.0                                  # maze door (gap in the red frame) width
SCALE_TOL = 0.05                                # +-5 % size before asking to move the camera
ANGLE_TOL_DEG = 2.0
ORIENTATION_EVERY = 10                          # frames between orientation checks in the live loop


# --------------------------------------------------------------------------- geometry
def _rotate_cw(v: np.ndarray, k: int) -> np.ndarray:
    """Rotates image vectors (x right, y down) by k * 90 deg clockwise."""
    v = np.asarray(v, dtype=np.float64)
    for _ in range(k % 4):
        v = np.column_stack([-v[:, 1], v[:, 0]])
    return v


def _canvas_ppm(config: dict) -> float:
    b = config["board"]
    return np.ptp(np.asarray(b["aruco_dst_pts"], dtype=np.float64)[:, 0]) / float(b["width_mm"])


def target_layout(config: dict, frame_size: tuple[int, int] = (1280, 720)) -> dict:
    """Target positions in the camera image (TL, TR, BR, BL in canvas order):
    'red' = outer corners of the red maze, 'board' = board outline (blue walls),
    'exit' / 'entrances' = mid points of the red top / bottom sides (for the labels)."""
    b, h = config["board"], config["homography"]
    outline = np.asarray(b["aruco_dst_pts"], dtype=np.float64)
    red = np.asarray(b["red_corner_dst_px"], dtype=np.float64)
    scale = float(h.get("guide_px_per_mm", 2.5)) / _canvas_ppm(config)
    centre_canvas = outline.mean(axis=0)
    centre_img = np.asarray(h.get("guide_center_px", [frame_size[0] / 2, frame_size[1] / 2]), dtype=np.float64)
    k = int(h["corner_rotation"])

    side_mid = (red + np.roll(red, -1, axis=0)) / 2         # top, right, bottom, left

    def to_img(p):
        return centre_img + scale * _rotate_cw(np.atleast_2d(p) - centre_canvas, k)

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
    a, c = 2, band - 2                                   # stay inside the wall band
    return [red[y0 + a:y0 + c, x0 + band:x1 - band].any(axis=0),
            red[y0 + band:y1 - band, x1 - c:x1 - a].any(axis=1),
            red[y1 - c:y1 - a, x0 + band:x1 - band].any(axis=0),
            red[y0 + band:y1 - band, x0 + a:x0 + c].any(axis=1)]


def _count_doors(profile: np.ndarray, door_px: float) -> int:
    """Gaps in a side whose length looks like a maze door (glare or a hand gives longer gaps)."""
    p = cv2.morphologyEx(profile.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))[0] > 0
    gaps = np.flatnonzero(np.diff(np.r_[1, p.astype(int), 1]))           # [start, end) pairs of zeros
    lengths = gaps[1::2] - gaps[0::2]
    return int(((lengths >= 0.6 * door_px) & (lengths <= 1.6 * door_px)).sum())


def detect_orientation(frame: np.ndarray, H: np.ndarray, config: dict) -> dict:
    """Finds the side with the 3 entrances in the warped canvas (most door-sized gaps).
    Returns {'ok', 'entrance_side', 'board_turns_cw', 'suggested_rotation', 'doors', 'fractions'}:
      board_turns_cw: 90-deg clockwise turns to give the board (keeping corner_rotation),
      suggested_rotation: corner_rotation that fits the board as it is now. None if unsure."""
    profiles = _side_profiles(hg.warp_board(frame, H, config), config)
    door_px = DOOR_MM * _canvas_ppm(config)
    doors = np.array([_count_doors(p, door_px) for p in profiles])
    fr = np.array([p.mean() for p in profiles])
    order = np.argsort(-doors, kind="stable")
    if doors[order[0]] < 2 or doors[order[0]] == doors[order[1]]:
        return {"ok": None, "entrance_side": None, "board_turns_cw": None,
                "suggested_rotation": None, "doors": doors, "fractions": fr}
    m = int(order[0])
    k = int(config["homography"]["corner_rotation"])
    return {"ok": m == ENTRANCE_SIDE, "entrance_side": SIDES[m],
            "board_turns_cw": (ENTRANCE_SIDE - m) % 4,
            "suggested_rotation": (k + m - ENTRANCE_SIDE) % 4, "doors": doors, "fractions": fr}


def _edge_angles(q: np.ndarray) -> np.ndarray:
    d = np.roll(q, -1, axis=0) - q
    return np.arctan2(d[:, 1], d[:, 0])


def assess(corners: np.ndarray, target: np.ndarray, tol_px: float) -> dict:
    """Compares detected corners with the target. Returns errors and text hints (English)."""
    corners, target = np.asarray(corners, np.float64), np.asarray(target, np.float64)
    err = np.linalg.norm(corners - target, axis=1)
    shift = target.mean(axis=0) - corners.mean(axis=0)          # how the board has to move
    per = lambda q: np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1).sum()  # noqa: E731
    scale = per(corners) / per(target)
    dang = np.degrees(np.angle(np.exp(1j * (_edge_angles(corners) - _edge_angles(target)))).mean())
    hints = []
    if abs(scale - 1) > SCALE_TOL:
        hints.append(f"board {abs(scale - 1):.0%} too {'big: RAISE' if scale > 1 else 'small: LOWER'} the camera")
    if abs(dang) > ANGLE_TOL_DEG:
        hints.append(f"turn the board {abs(dang):.1f} deg {'counter-clockwise' if dang > 0 else 'clockwise'}")
    if abs(shift[0]) > tol_px / 2:
        hints.append(f"move the board {'RIGHT' if shift[0] > 0 else 'LEFT'} {abs(shift[0]):.0f} px")
    if abs(shift[1]) > tol_px / 2:
        hints.append(f"move the board {'DOWN' if shift[1] > 0 else 'UP'} {abs(shift[1]):.0f} px")
    return {"corner_error_px": err, "max_error_px": float(err.max()), "shift_px": shift,
            "scale": float(scale), "angle_deg": float(dang),
            "aligned": bool(err.max() <= tol_px), "hints": hints}


def check_placement(frame: np.ndarray, config: dict, with_orientation: bool = True) -> dict:
    """One-frame check (frame already undistorted). Keys: found, corners, target, aligned,
    max_error_px, hints, orientation, ready (aligned and orientation ok)."""
    target = target_layout(config, (frame.shape[1], frame.shape[0]))
    try:
        H = hg.compute_homography(frame, config)
    except RuntimeError:
        return {"found": False, "target": target, "aligned": False, "ready": False,
                "hints": ["red maze not found: is the whole board in view?"], "orientation": None}
    corners = hg.get_last_corners()
    res = {"found": True, "corners": corners, "target": target, "H": H}
    res.update(assess(corners, target["red"], float(config["homography"].get("guide_tolerance_px", 20))))
    res["orientation"] = detect_orientation(frame, H, config) if with_orientation else None
    o = res["orientation"]
    if o is not None and o["ok"] is False:
        turns = {1: "90 deg clockwise", 2: "180 deg", 3: "90 deg counter-clockwise"}[o["board_turns_cw"]]
        res["hints"].insert(0, f"WRONG ORIENTATION: turn the board {turns} "
                               f"(or set homography.corner_rotation: {o['suggested_rotation']})")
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
    for name, p in (("EXIT (1 gap)", t["exit"]), ("3 ENTRANCES (FRONT)", t["entrances"])):
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(view, name, (int(p[0] - tw / 2), int(p[1] + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    if res.get("found"):
        for c, tg in zip(res["corners"], t["red"]):
            cv2.circle(view, tuple(int(v) for v in c), 7, (255, 0, 255), 2)
            if np.linalg.norm(c - tg) > 3:
                cv2.arrowedLine(view, tuple(int(v) for v in c), tuple(int(v) for v in tg), (255, 0, 255), 2,
                                tipLength=0.2)
    lines = (["READY - press ENTER"] if res.get("ready") else []) + res["hints"]
    if res.get("found"):
        lines.append(f"max corner error {res['max_error_px']:.0f} px")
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
            # the orientation check warps the image: do it every few frames, or while it is not ok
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
            if key == ord("f"):
                print("Placement accepted without alignment")
                return True
            if key in (ord("q"), 27):
                return False
    finally:
        cv2.destroyWindow(window)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Board placement guide")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--image", default=None, help="saved raw camera image instead of the camera")
    args = parser.parse_args()
    cfg = load_config()
    still = cv2.imread(args.image) if args.image else None
    if args.image and still is None:
        print(f"Cannot read {args.image}")
        return 1
    cap = None if still is not None else open_camera(cfg, args.camera)
    try:
        accepted = run_board_guide(cap, cfg, still)
    finally:
        if cap is not None:
            cap.release()
    print("Board placement accepted" if accepted else "Board placement cancelled")
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
