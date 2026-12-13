"""FR-001 Run set-up and start/goal definition - verification tests (simulation).

System requirements and verification method:
    FR-1.001  Goal known (configuration or marker)          I + D   no test here
    FR-1.002  Start identification; no start off a start    T       TestFR1002 (this file)
    FR-1.003  (removed)
    FR-1.004  Platform level at power-up and at each run    I       no test here

FR-1.002 test (simulation): real photos of the empty board, rectified as main.py does, with a
synthetic marble drawn at each position. main.Game runs in tour mode with a DryRunBridge (no
Arduino), as in a real run: the marble is shown for a few frames and then SPACE is pressed.
    Positive cases: marble on the start of the route (a, b or c), also 20 px out of the gap
        (on the lane, about to enter).
        Pass: the game starts (PLAYING) and the message names that start.
    Negative cases: marble on the other two starts, on the exit d, in the maze centre, in the
        maze 60 px from the start, on the return lane between two starts.
        Pass: the game does not start (stays in WAIT_START).
    N_TRIALS trials per case (photo and +-3 px jitter change between trials; positions taken from
    the doors found on the photo of that trial). Criterion: every trial of every case passes.
FR-1.002 with the camera (--live, TestFR1002Live): same cases with the real marble. The empty
    board is mapped (SPACE), then each case shows a yellow target: put the marble on it, SPACE.
    main.Game runs in tour mode on the live frames, with a DryRunBridge (the platform is not moved).

Evidence: tests/output/fr001/fr1002_start_identification.png (see README.md there).

Run (from any folder):
    python tests/test_fr001.py -v                                    # simulation
    python tests/test_fr001.py -v --live [--camera 1] [--trials 2]   # camera; keys SPACE, s skip, q quit
"""
import argparse
import os
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "solver", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main as game_main  # noqa: E402
from planning import astar  # noqa: E402
from utils import load_config  # noqa: E402
from vision import homography as hg  # noqa: E402

# Nominal photos: board level and empty, no hands
PHOTOS = [REPO / "experiments" / f"board_raw_20261207_{t}.png" for t in ("131859", "131903", "142321")]
EVIDENCE_DIR = Path(__file__).resolve().parent / "output" / "fr001"
STARTS = ("a", "b", "c")          # the 3 start positions (entrances)
N_TRIALS = 5                      # trials per case
JITTER_PX = 3                     # random placement error of the marble in each trial
WAIT_FRAMES = 15                  # frames with the marble before SPACE (the tracker locks on)
FPS = 30.0
MARBLE_HSV = (75, 180, 220)       # inside hsv_ranges.ball_green, like the real marble


# --------------------------------------------------------------------------- helpers
def imread(path) -> np.ndarray | None:
    """Reads an image also when the path has accents (Windows)."""
    data = np.fromfile(str(path), np.uint8) if Path(path).exists() else np.empty(0, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite(path, img) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if ok:
        buf.tofile(str(path))


def make_config() -> dict:
    cfg = load_config()
    cfg["tracker"]["parallax_correction"] = False   # the drawn marble is where the camera sees it
    return cfg


def rectify(frame: np.ndarray, cfg: dict) -> np.ndarray:
    hg.reset_homography()
    frame = hg.apply_calibration(frame, cfg)
    return hg.warp_board(frame, hg.compute_homography(frame, cfg), cfg)


def with_marble(board: np.ndarray, p, cfg: dict) -> np.ndarray:
    img = board.copy()
    bgr = cv2.cvtColor(np.uint8([[MARBLE_HSV]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
    cv2.circle(img, (int(round(p[0])), int(round(p[1]))), int(cfg["board"]["ball_radius_px"]), bgr, -1, cv2.LINE_AA)
    return img


def free_point(grid: np.ndarray, p) -> tuple[int, int]:
    """Closest free point of an occupancy grid to p (canvas px)."""
    return astar.cell_to_px(astar.nearest_free_cell(grid, astar.px_to_cell(p)))


def placements(maps: dict, start: str, tol: float) -> list[tuple[str, tuple[int, int], bool]]:
    """(name, canvas px, should the game start) for one start door."""
    doors, maze, lane = maps["doors"], maps["grid"][game_main.MAZE], maps["grid"][game_main.BACK]
    sx, sy = doors[start]
    x0, y0, x1, y1 = maps["maze_box"]
    others = [k for k in STARTS if k != start]
    out = [(f"start {start}", (sx, sy), True),
           (f"start {start}, 20 px out", (sx, sy - 20), True)]           # just outside the gap
    out += [(f"other start {k}", doors[k], False) for k in others]
    out += [("exit d", doors["d"], False),
            ("maze centre", free_point(maze, ((x0 + x1) / 2, (y0 + y1) / 2)), False),
            (f"maze, {1.5 * tol:.0f} px from {start}", free_point(maze, (sx, sy + 1.5 * tol)), False),
            ("return lane", free_point(lane, ((doors["a"][0] + doors["b"][0]) / 2, y0 - 30)), False)]
    return out


def play(cfg, maps, board, start, p) -> tuple[bool, str]:
    """One trial: tour route start -> d, marble at p for WAIT_FRAMES, then SPACE.
    Returns (the game started, message shown before SPACE)."""
    game = game_main.Game(cfg, "tour", game_main.DryRunBridge(), maps)
    if not game.set_route([start, "d"]):
        raise RuntimeError(game.message)
    img, t = with_marble(board, p, cfg), 0.0
    for _ in range(WAIT_FRAMES):
        game.step(img, t)
        t += 1.0 / FPS
    message = game.message
    game.step(img, t, key=game_main.KEY_SPACE)
    return game.state == game_main.PLAYING, message


# --------------------------------------------------------------------------- evidence
def draw_start(board, rows, start, maps, tol) -> np.ndarray:
    """Board with every placement for one start: green circle = started, red X = did not start.
    The yellow circle is the start tolerance (game.start_tolerance_px)."""
    img = board.copy()
    cv2.circle(img, maps["doors"][start], int(tol), (0, 220, 255), 2, cv2.LINE_AA)
    for r in rows:
        p = tuple(int(v) for v in r["p"])
        if r["started"] == r["trials"]:
            cv2.circle(img, p, 14, (0, 170, 0), 4, cv2.LINE_AA)
        elif r["started"] == 0:
            cv2.drawMarker(img, p, (0, 0, 220), cv2.MARKER_TILTED_CROSS, 26, 4, cv2.LINE_AA)
        else:
            cv2.drawMarker(img, p, (0, 140, 255), cv2.MARKER_DIAMOND, 26, 4, cv2.LINE_AA)
    ok = all(r["ok"] for r in rows)
    head = np.full((40, img.shape[1], 3), (40, 150, 40) if ok else (40, 40, 200), np.uint8)
    cv2.putText(head, f"{'PASS' if ok else 'FAIL'}  route {start} -> d: "
                      f"{sum(r['passed'] for r in rows)}/{sum(r['trials'] for r in rows)} trials",
                (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([head, img])


def save_evidence(tiles, path) -> None:
    row = np.hstack([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles])
    row = cv2.resize(row, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    head = np.full((74, row.shape[1], 3), 255, np.uint8)
    for i, line in enumerate(("FR-1.002 - the game starts only with the marble on the start of the route",
                              "green circle: started (all trials)   red X: did not start   yellow: start tolerance")):
        cv2.putText(head, line, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    imwrite(path, np.vstack([head, row]))
    print(f"\n    evidence: {path} ", end="", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- test
def evaluate(row, started, message) -> None:
    named = f"door {row['start']}:" in message and "SPACE" in message
    row["started"] += started
    row["named"] += named
    row["passed"] += (started and named) if row["expected"] else not started
    row["ok"] = row["passed"] == row["trials"]


def report(rows, board, maps, tol, name, title) -> None:
    print(f"\n\n{title} (start of the route, marble position, trials passed)")
    for r in rows:
        print(f"  [{'PASS' if r['ok'] else 'FAIL'}] route {r['start']}->d  {r['case']:<24} "
              f"expected {'start' if r['expected'] else 'no start':<8}  started {r['started']}/{r['trials']}"
              f"  passed {r['passed']}/{r['trials']}")
    save_evidence([draw_start(board, [r for r in rows if r["start"] == s], s, maps, tol) for s in STARTS],
                  EVIDENCE_DIR / f"{name}.png")


class FR1002Checks:
    def test_identifies_the_start(self):
        """Marble on the start of the route: the game starts and the message names that start."""
        for r in (r for r in self.rows if r["expected"] and r["trials"]):
            with self.subTest(route=f"{r['start']}->d", case=r["case"]):
                self.assertEqual(r["started"], r["trials"], "the game did not start")
                self.assertEqual(r["named"], r["trials"], "the start was not identified")

    def test_no_start_outside_the_start(self):
        """Marble anywhere else: the game does not start."""
        for r in (r for r in self.rows if not r["expected"] and r["trials"]):
            with self.subTest(route=f"{r['start']}->d", case=r["case"]):
                self.assertEqual(r["started"], 0, f"the game started {r['started']}/{r['trials']} times")


@unittest.skipUnless(all(p.exists() for p in PHOTOS), "needs the board_raw photos in experiments/")
class TestFR1002(FR1002Checks, unittest.TestCase):
    """FR-1.002 Start identification (simulation)."""

    @classmethod
    def setUpClass(cls):
        cfg = make_config()
        tol = float(game_main.game_cfg(cfg)["start_tolerance_px"])
        boards = [rectify(imread(p), cfg) for p in PHOTOS]
        all_maps = [game_main.build_maps(b, cfg) for b in boards]
        rng = np.random.default_rng(0)
        cls.rows = []
        for start in STARTS:
            for c, (name, p, expected) in enumerate(placements(all_maps[-1], start, tol)):
                row = {"start": start, "case": name, "p": p, "expected": expected,
                       "trials": N_TRIALS, "started": 0, "named": 0, "passed": 0}
                for k in range(N_TRIALS):
                    i = k % len(boards)
                    q = placements(all_maps[i], start, tol)[c][1]          # doors of this photo
                    jitter = rng.integers(-JITTER_PX, JITTER_PX + 1, size=2)
                    evaluate(row, *play(cfg, all_maps[i], boards[i], start, np.add(q, jitter)))
                cls.rows.append(row)
        report(cls.rows, boards[-1], all_maps[-1], tol, "fr1002_start_identification", "FR-1.002 simulation")


# --------------------------------------------------------------------------- camera
WINDOW = "FR-1.002 live"


def wait_space(cam, text, target=None, tol=None):
    """Shows the live rectified board (and the target) until SPACE / s / q. Returns the key."""
    while True:
        canvas = cam.canvas()
        img = canvas.copy() if canvas is not None else np.zeros((661, 640, 3), np.uint8)
        if target is not None:
            cv2.circle(img, tuple(int(v) for v in target), int(tol), (0, 220, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(img, tuple(int(v) for v in target), (0, 220, 255), cv2.MARKER_CROSS, 20, 2)
        for i, line in enumerate((text, "SPACE ok   s skip   q quit")):
            cv2.putText(img, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, line, (8, 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(" "), ord("s"), ord("q")):
            return chr(key)


def play_live(cfg, maps, cam, start) -> tuple[bool, str]:
    """One live trial: tour route start -> d, WAIT_FRAMES live frames, then SPACE."""
    game = game_main.Game(cfg, "tour", game_main.DryRunBridge(), maps)
    if not game.set_route([start, "d"]):
        raise RuntimeError(game.message)
    t0 = time.perf_counter()
    for _ in range(WAIT_FRAMES):
        game.step(cam.canvas(), time.perf_counter() - t0)
    message = game.message
    game.step(cam.canvas(), time.perf_counter() - t0, key=game_main.KEY_SPACE)
    return game.state == game_main.PLAYING, message


class TestFR1002Live(FR1002Checks, unittest.TestCase):
    """FR-1.002 Start identification with the camera and the real marble."""

    @classmethod
    def setUpClass(cls):
        if os.environ.get("FR001_LIVE") != "1":
            raise unittest.SkipTest("camera test: run with --live")
        cfg = load_config()
        tol = float(game_main.game_cfg(cfg)["start_tolerance_px"])
        cam_id = os.environ.get("FR001_CAMERA", "")
        trials = int(os.environ.get("FR001_TRIALS", "1"))
        cam = game_main.Camera(cfg, int(cam_id) if cam_id else None)
        cls.rows = []
        try:
            hg.reset_homography()
            if wait_space(cam, "Empty board: no marble, no hands") == "q":
                raise unittest.SkipTest("cancelled")
            reference = cam.empty_board(10)
            maps = game_main.build_maps(reference, cfg)
            print(f"\ndoors found: {maps['doors']}")
            for start in STARTS:
                for name, p, expected in placements(maps, start, tol):
                    row = {"start": start, "case": name, "p": p, "expected": expected,
                           "trials": 0, "started": 0, "named": 0, "passed": 0, "ok": True}
                    for k in range(trials):
                        key = wait_space(cam, f"route {start}->d: marble on '{name}' ({k + 1}/{trials})", p, tol)
                        if key == "q":
                            cls.rows.append(row)
                            raise KeyboardInterrupt
                        if key == "s":
                            continue
                        row["trials"] += 1
                        evaluate(row, *play_live(cfg, maps, cam, start))
                        print(f"  route {start}->d  {name:<24} started {row['started']}/{row['trials']}")
                    cls.rows.append(row)
        except KeyboardInterrupt:
            print("stopped by the user")
        finally:
            cam.release()
            cv2.destroyAllWindows()
        report([r for r in cls.rows if r["trials"]], reference, maps, tol, "fr1002_start_identification_live",
               "FR-1.002 camera")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--live", action="store_true", help="FR-1.002 with the camera and the real marble")
    ap.add_argument("--camera", default="", help="camera id (default: settings.yaml)")
    ap.add_argument("--trials", default="1", help="live trials per case")
    args, rest = ap.parse_known_args()
    os.environ.update(FR001_LIVE="1" if args.live else "0", FR001_CAMERA=args.camera, FR001_TRIALS=args.trials)
    unittest.main(argv=[sys.argv[0]] + rest)
