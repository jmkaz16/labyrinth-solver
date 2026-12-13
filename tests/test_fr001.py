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
    N_TRIALS trials per case (photo and +-3 px jitter change between trials).
    Criterion: every trial of every case passes.

Evidence: tests/output/fr001/fr1002_start_identification.png (see README.md there).

Run (from any folder):
    python tests/test_fr001.py -v
"""
import sys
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
@unittest.skipUnless(all(p.exists() for p in PHOTOS), "needs the board_raw photos in experiments/")
class TestFR1002(unittest.TestCase):
    """FR-1.002 Start identification: the system identifies the start the marble is on and does
    not start a run if the marble is not on it."""

    @classmethod
    def setUpClass(cls):
        cfg = make_config()
        tol = float(game_main.game_cfg(cfg)["start_tolerance_px"])
        boards = [rectify(imread(p), cfg) for p in PHOTOS]
        all_maps = [game_main.build_maps(b, cfg) for b in boards]
        rng = np.random.default_rng(0)
        cls.rows = []
        for start in STARTS:
            for name, p, expected in placements(all_maps[-1], start, tol):
                row = {"start": start, "case": name, "p": p, "expected": expected,
                       "trials": N_TRIALS, "started": 0, "named": 0, "passed": 0}
                for k in range(N_TRIALS):
                    i = k % len(boards)
                    jitter = rng.integers(-JITTER_PX, JITTER_PX + 1, size=2)
                    started, message = play(cfg, all_maps[i], boards[i], start, np.add(p, jitter))
                    named = f"door {start}:" in message and "SPACE" in message
                    row["started"] += started
                    row["named"] += named
                    row["passed"] += (started and named) if expected else not started
                row["ok"] = row["passed"] == N_TRIALS
                cls.rows.append(row)
        print("\n\nFR-1.002 results (start of the route, marble position, trials passed)")
        for r in cls.rows:
            print(f"  [{'PASS' if r['ok'] else 'FAIL'}] route {r['start']}->d  {r['case']:<24} "
                  f"expected {'start' if r['expected'] else 'no start':<8}  started {r['started']}/{r['trials']}"
                  f"  passed {r['passed']}/{r['trials']}")
        save_evidence([draw_start(boards[-1], [r for r in cls.rows if r["start"] == s], s, all_maps[-1], tol)
                       for s in STARTS], EVIDENCE_DIR / "fr1002_start_identification.png")

    def test_identifies_the_start(self):
        """Marble on the start of the route: the game starts and the message names that start."""
        for r in (r for r in self.rows if r["expected"]):
            with self.subTest(route=f"{r['start']}->d", case=r["case"]):
                self.assertEqual(r["started"], r["trials"], "the game did not start")
                self.assertEqual(r["named"], r["trials"], "the start was not identified")

    def test_no_start_outside_the_start(self):
        """Marble anywhere else: the game does not start."""
        for r in (r for r in self.rows if not r["expected"]):
            with self.subTest(route=f"{r['start']}->d", case=r["case"]):
                self.assertEqual(r["started"], 0, f"the game started {r['started']}/{r['trials']} times")


if __name__ == "__main__":
    unittest.main()
