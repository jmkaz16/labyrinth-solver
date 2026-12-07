"""Entrance / exit selection by pointing with a finger (main.py INIT, after the board guide).

The user points at a door of the maze with a finger and keeps it there for doors.dwell_s:
the first door pointed at is the ENTRANCE, the second one the EXIT. For the next game a new
entrance is pointed at, and the marble goes back from the old exit to it along the return lane.

Only the 4 doors of the red maze frame can be chosen (3 at the top = platform front, 1 at the
bottom), never any other point of the board:

    door_positions(warped_empty, config)   -> the 4 doors [(x, y)] in canvas px
    hand_mask(warped, reference, config)   -> bool mask of what changed against the empty board
    find_fingertip(mask, config)           -> (x, y) of the fingertip, or None
    DoorSelector(reference, config, n=2)   -> .update(warped, t) once per frame
    run_door_selection(cap, config, n=2)   -> DoorSelection, or None if cancelled

Doors are named a, b, c (front, left to right on the canvas) and d (back), the order of
doors.positions_px. The result goes straight to the A* (planning.astar.plan_path):

    sel = run_door_selection(cap, config, n=3)          # e.g. sel.labels == ["a", "d", "c"]
    path        = plan_path(grid,        *sel.maze_leg())     # entrance -> exit
    path_return = plan_path(grid_return, *sel.return_leg())   # exit -> new entrance

1. Reference: the rectified board without hand (and without marble), taken at the start.
2. Hand: pixels whose CHROMATICITY (r, g, b = R, G, B / (R + G + B)) differs from the
   reference by more than doors.chroma_threshold. A shadow makes a pixel darker but keeps its
   chromaticity, or makes it bluer when the shadow is lit by ambient light (darker and less red:
   ignored), while skin on the white floor (warmer) or on the red walls (less red but brighter)
   changes it a lot. Pixels darker than
   doors.min_brightness (mean of B, G, R) have no reliable colour: there only something much
   brighter than the reference counts (skin over a dark floor; a shadow is never brighter).
   The hand is the biggest blob (>= doors.min_hand_area_px) that reaches the canvas border
   (an arm always comes from outside the board).
3. Fingertip: the hand pixels furthest from the point where the hand enters the canvas.
4. Door: the door closest to the fingertip, if closer than doors.snap_px. A door is chosen when
   the fingertip stays on it for doors.dwell_s. Then the hand must leave the board (no hand found)
   before the next door can be chosen, so moving the hand over another door does not choose it
   by mistake. A door equal to the previous choice is ignored (the exit cannot be the entrance).

Door positions: doors.positions_px (measured on the real board after the homography), each one
moved to the gap that find_openings() detects within doors.match_px, if any. Other detected
gaps (shadows, glare) are ignored.

Run it alone:
    python solver/vision/door_selector.py            # entrance + exit
    python solver/vision/door_selector.py --doors 3  # entrance + exit + new entrance (return)
Keys: R new reference and start again, M show what is taken as hand (magenta), Q/ESC cancel.
On screen: yellow dot = fingertip found; yellow arc around a door = dwell progress; the door
turns green (ENTRANCE), red (EXIT) or magenta (NEW ENTRANCE) when chosen.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402
from vision import map_builder as mb  # noqa: E402

DEFAULTS = {
    "positions_px": [[130, 83], [345, 83], [548, 83], [355, 578]],   # 3 top (front), 1 bottom
    "match_px": 30,            # a detected gap this close to a door position moves the door to it
    "snap_px": 45,             # fingertip -> door distance to point at that door
    "dwell_s": 1.0,            # time on the door to choose it
    "chroma_threshold": 0.035, # chromaticity change for a hand pixel (neutral shadows: ~0)
    "min_brightness": 50.0,    # darker pixels are ignored (no reliable colour)
    "min_hand_area_px": 1500,  # smaller changes are not a hand (the marble is ~1500 px)
    "entry_max_px": 40,        # the hand must reach this close to the canvas border
    "reference_frames": 10,    # frames averaged for the reference
}
NAMES = ("ENTRANCE", "EXIT", "NEW ENTRANCE")
DOOR_LABELS = ("a", "b", "c", "d")      # order of doors.positions_px: a b c front, d back


def _cfg(config: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(config.get("doors", {}) or {})
    return out


# --------------------------------------------------------------------------- doors
def door_positions(warped_empty: np.ndarray, config: dict) -> list[tuple[int, int]]:
    """The 4 selectable doors in canvas px, always in the order of doors.positions_px."""
    dc = _cfg(config)
    try:
        found = mb.find_openings(warped_empty, config)
    except (RuntimeError, ValueError):
        found = []
    out = []
    for p in dc["positions_px"]:
        p = (int(p[0]), int(p[1]))
        if found:
            d = [np.hypot(q[0] - p[0], q[1] - p[1]) for q in found]
            i = int(np.argmin(d))
            if d[i] <= dc["match_px"]:
                p = (int(found[i][0]), int(found[i][1]))
        out.append(p)
    return out


def nearest_door(p, doors, max_dist: float) -> int | None:
    """Index of the door closest to p if it is closer than max_dist, else None."""
    if p is None:
        return None
    d = np.hypot(*(np.asarray(doors, dtype=float) - np.asarray(p, dtype=float)).T)
    i = int(np.argmin(d))
    return i if d[i] <= max_dist else None


# --------------------------------------------------------------------------- hand
def make_reference(warped_frames: list[np.ndarray]) -> np.ndarray:
    """Average of a few rectified frames of the empty board (less camera noise)."""
    return np.mean(np.stack(warped_frames).astype(np.float32), axis=0).round().astype(np.uint8)


def _chromaticity(img: np.ndarray):
    """(b, g, r, brightness): each channel / their sum (shadow invariant), and mean of B, G, R."""
    b, g, r = cv2.split(img.astype(np.float32))
    total = b + g + r + 1e-3
    return b / total, g / total, r / total, total / 3


def hand_mask(warped: np.ndarray, reference: np.ndarray, config: dict) -> np.ndarray:
    """True where the image differs from the empty board (hand, arm, marble...)."""
    dc = _cfg(config)
    cur, ref = _chromaticity(warped), _chromaticity(reference)
    d = np.sqrt(sum((c - r) ** 2 for c, r in zip(cur[:3], ref[:3])))
    lo = float(dc["min_brightness"])
    reliable = (cur[3] >= lo) & (ref[3] >= lo)
    lit_up = cur[3] > 1.5 * ref[3] + lo          # something bright over a dark place: not a shadow
    # shadow lit by bluish ambient light: darker, red goes DOWN and blue UP, green almost the same.
    # Skin is warmer than the floor (red up) and over the red walls it raises green a lot.
    db, dg, dr = (c - r for c, r in zip(cur[:3], ref[:3]))
    bluish_shadow = (cur[3] < 0.9 * ref[3]) & (dr <= 0.01) & (db >= 0) & (np.abs(dg) < 0.5 * (db - dr))
    m = (((d > float(dc["chroma_threshold"])) & reliable & ~bluish_shadow) | lit_up).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # bridges the arm where it crosses a wall of almost the same colour (wall ~13 px wide)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    return m > 0


def find_fingertip(mask: np.ndarray, config: dict) -> tuple[float, float] | None:
    """Fingertip of the biggest blob that reaches the canvas border, or None if no hand."""
    dc = _cfg(config)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    h, w = mask.shape
    best, best_area = None, float(dc["min_hand_area_px"])
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < best_area:
            continue
        x, y, bw, bh = stats[i, :4]
        border = min(x, y, w - (x + bw), h - (y + bh))
        if border <= dc["entry_max_px"]:
            best, best_area = i, area
    if best is None:
        return None
    ys, xs = np.nonzero(labels == best)
    border = np.minimum.reduce([xs, ys, w - 1 - xs, h - 1 - ys])
    entry = np.array([xs[border <= border.min() + 3].mean(), ys[border <= border.min() + 3].mean()])
    dist = np.hypot(xs - entry[0], ys - entry[1])
    far = np.argsort(dist)[-15:]                       # a few furthest pixels: steadier tip
    return float(xs[far].mean()), float(ys[far].mean())


# --------------------------------------------------------------------------- result
@dataclass
class DoorSelection:
    """Doors chosen by pointing, ready to be passed to planning.astar.plan_path()."""
    labels: list[str]                           # chosen doors in order, e.g. ["a", "d"]
    doors_px: dict[str, tuple[int, int]]        # the 4 doors by label, canvas px
    reference: np.ndarray | None = None         # rectified empty board (for map_builder)

    def _px(self, k: int) -> tuple[int, int]:
        if len(self.labels) <= k:
            raise ValueError(f"no {NAMES[k]} was chosen (doors {self.labels})")
        return self.doors_px[self.labels[k]]

    @property
    def entrance_px(self) -> tuple[int, int]:
        return self._px(0)

    @property
    def exit_px(self) -> tuple[int, int]:
        return self._px(1)

    @property
    def new_entrance_px(self) -> tuple[int, int] | None:
        return self._px(2) if len(self.labels) > 2 else None

    def maze_leg(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """(start_px, goal_px) for the maze A*: entrance -> exit."""
        return self.entrance_px, self.exit_px

    def return_leg(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """(start_px, goal_px) for the return A*: exit -> new entrance."""
        return self.exit_px, self._px(2)


# --------------------------------------------------------------------------- selection
class DoorSelector:
    """Chooses n doors by pointing. Call update() once per rectified frame."""

    def __init__(self, reference: np.ndarray, config: dict, n: int = 2,
                 doors: list[tuple[int, int]] | None = None):
        self.config, self.n = config, int(n)
        self.dc = _cfg(config)
        self.reference = reference
        self.doors = list(doors) if doors is not None else door_positions(reference, config)
        self.chosen: list[int] = []            # door indices, in order
        self._cand, self._since = None, None
        self._wait_clear = False
        self.state: dict = {}

    @property
    def done(self) -> bool:
        return len(self.chosen) >= self.n

    @property
    def chosen_px(self) -> list[tuple[int, int]]:
        return [self.doors[i] for i in self.chosen]

    @property
    def chosen_labels(self) -> list[str]:
        return [DOOR_LABELS[i] for i in self.chosen]

    def result(self) -> DoorSelection:
        return DoorSelection(self.chosen_labels, dict(zip(DOOR_LABELS, self.doors)), self.reference)

    def update(self, warped: np.ndarray, t: float | None = None) -> dict:
        """Returns a dict: 'tip', 'candidate' (door index or None), 'progress' (0..1),
        'chosen' (door indices), 'new' (index chosen in this frame or None), 'waiting_clear',
        'done', 'message'."""
        t = time.monotonic() if t is None else float(t)
        mask = hand_mask(warped, self.reference, self.config)
        tip = find_fingertip(mask, self.config)
        st = {"mask": mask, "tip": tip, "candidate": None, "progress": 0.0, "new": None, "message": ""}

        if self._wait_clear:
            if tip is None:
                self._wait_clear = False
            else:
                st["message"] = "move the hand away"
        door = None if (self._wait_clear or self.done) else nearest_door(tip, self.doors, self.dc["snap_px"])
        if door is not None and self.chosen and door == self.chosen[-1]:
            st["message"] = "already chosen: point at another door"
            door = None

        if door != self._cand:
            self._cand, self._since = door, t
        if door is not None:
            st["candidate"] = door
            st["progress"] = min(1.0, (t - self._since) / float(self.dc["dwell_s"]))
            if st["progress"] >= 1.0:
                self.chosen.append(door)
                st["new"] = door
                self._cand, self._wait_clear = None, True
        st.update(chosen=list(self.chosen), waiting_clear=self._wait_clear, done=self.done)
        self.state = st
        return st


def draw_selection(warped: np.ndarray, sel: DoorSelector, show_mask: bool = False) -> np.ndarray:
    """Rectified image with the doors, the fingertip and the dwell progress
    (and the hand mask in magenta if show_mask)."""
    img = warped.copy()
    st, snap = sel.state, int(sel.dc["snap_px"])
    if show_mask and st.get("mask") is not None:
        img[st["mask"]] = (0.5 * img[st["mask"]] + (127, 0, 127)).astype(np.uint8)
    colours = [(0, 200, 0), (0, 0, 255), (255, 0, 255)]
    for i, (x, y) in enumerate(sel.doors):
        cv2.circle(img, (x, y), snap, (200, 200, 200), 1)
        cv2.putText(img, DOOR_LABELS[i], (x - 7, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    for k, i in enumerate(sel.chosen):
        x, y = sel.doors[i]
        cv2.circle(img, (x, y), snap, colours[k % 3], 3)
        cv2.putText(img, f"{NAMES[min(k, 2)]} ({DOOR_LABELS[i]})", (x - 55, y + snap + 18 if y < 330 else y - snap - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colours[k % 3], 2)
    if st.get("candidate") is not None:
        x, y = sel.doors[st["candidate"]]
        cv2.ellipse(img, (x, y), (snap, snap), -90, 0, 360 * st["progress"], (0, 255, 255), 4)
    if st.get("tip") is not None:
        cv2.circle(img, tuple(int(v) for v in st["tip"]), 6, (0, 255, 255), -1)
    k = len(sel.chosen)
    text = "DONE" if sel.done else f"Point at the {NAMES[min(k, 2)]} door"
    if st.get("message"):
        text += f"  ({st['message']})"
    cv2.putText(img, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img


def run_door_selection(cap, config: dict, n: int = 2, window: str = "door selection",
                       on_frame=None) -> DoorSelection | None:
    """Live selection with the camera (platform level, board placed, no marble, no hand).
    Returns the DoorSelection (labels, door px, reference rectified image), or None if cancelled.
    `on_frame(img, sel)` may draw extra things on the shown image."""
    dc = _cfg(config)
    hg.reset_homography()

    def grab():
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        frame = hg.apply_calibration(frame, config)
        return hg.warp_board(frame, hg.compute_homography(frame, config), config)

    show_mask = False
    try:
        while True:
            refs = [grab() for _ in range(int(dc["reference_frames"]))]   # keep the hands away
            sel = DoorSelector(make_reference(refs), config, n=n)
            while True:
                warped = grab()
                sel.update(warped)
                img = draw_selection(warped, sel, show_mask)
                if on_frame is not None:
                    img = on_frame(img, sel)
                cv2.imshow(window, img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    return None
                if key == ord("r"):
                    break
                if key == ord("m"):
                    show_mask = not show_mask
                if sel.done:
                    cv2.waitKey(700)
                    return sel.result()
    finally:
        cv2.destroyWindow(window)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Choose entrance/exit doors by pointing")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--doors", type=int, default=2, help="2 = entrance + exit, 3 = + new entrance")
    args = parser.parse_args()
    cfg = load_config()
    cap = open_camera(cfg, args.camera)
    try:
        res = run_door_selection(cap, cfg, n=args.doors)
    finally:
        cap.release()
    if res is None:
        print("Door selection cancelled")
        return 1
    for name, label in zip(NAMES, res.labels):
        print(f"{name}: door {label} {res.doors_px[label]}")
    print(f"maze A*:   plan_path(grid, {res.maze_leg()[0]}, {res.maze_leg()[1]})")
    if res.new_entrance_px is not None:
        print(f"return A*: plan_path(grid_return, {res.return_leg()[0]}, {res.return_leg()[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
