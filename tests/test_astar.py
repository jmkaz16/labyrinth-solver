"""Test of solver/planning/astar.py chained with solver/vision/map_builder.py.

Input: a WARPED image (640x661) made by the homography (experiments/board_warped_*.png),
board flat and without marble. Parameters from config/settings.yaml.

Chain tested (the same one main.py will run):
    warped image -> map_builder: grid (maze), grid_return (return lane), openings (gaps)
                 -> astar.plan_route(grid, openings, start_letter, end_letter)
Letters A, B, C, D follow map_builder.find_openings (top to bottom, then left to right):
these are the letters the hand module sends.

Run from the repository root:
    python tests/test_astar.py --warped experiments/board_warped_20261207_142321.png --start A --end D
    python tests/test_astar.py --warped ... --start A --end D --next B   # + return D -> B (second A*)
    python -m unittest discover -s tests -p test_astar.py -v   # every pair of letters on the default photo

Checks (PASS / FAIL):
    1. Map: map_builder builds the grids and both letters exist.
    2. Route found: astar returns a non-empty route.
    3. Ends: the route starts at the start gap and ends at the end gap.
    4. Free cells: every point of the route is on a free cell of the grid used.
    5. Continuity: consecutive points are neighbours (8-connected) and no wall corner is cut.
    6. Right zone: the maze route stays inside the red square (never takes the return lane);
       the return route never enters the maze.
Saves tests/output/<photo>_route_<start>_<end>.png and shows it. Exit code 0 if all checks pass.
"""
from __future__ import annotations

import argparse
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOLVER_DIR = ROOT / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from utils import load_config  # noqa: E402
from vision.map_builder import (build_occupancy_grid, build_return_grid, find_openings,  # noqa: E402
                                _segment, _maze_box, _wall_band_px)
from planning.astar import plan_route, opening_letters, px_to_cell  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
DEFAULT_PHOTO = ROOT / "experiments" / "board_warped_20261207_142321.png"
MAZE_COLOR, RETURN_COLOR = (255, 0, 255), (0, 140, 255)       # BGR: magenta, orange


# ============================================================================ chain
def build_maps(warped: np.ndarray, cfg: dict) -> dict:
    """Output of map_builder that astar needs, plus the red square (for check 6)."""
    grid, _ = build_occupancy_grid(warped, cfg)
    return {
        "grid": grid,
        "grid_return": build_return_grid(warped, cfg),
        "openings": find_openings(warped, cfg),
        "box": _maze_box(_segment(warped, cfg)["red"], _wall_band_px(cfg) ** 2),
    }


# ============================================================================ checks (pure)
def ends_ok(path, start_px, end_px, cfg) -> tuple[bool, float, float]:
    """Route starts and ends at the gaps. astar may move a gap point to the nearest free cell,
    so the tolerance is the wall inflation plus two cells."""
    b = cfg["board"]
    tol = max(int(b["wall_inflation_px"]), int(b.get("return_inflation_px", 0))) + 2 * int(b["grid_cell_px"])
    d0 = float(np.hypot(path[0][0] - start_px[0], path[0][1] - start_px[1]))
    d1 = float(np.hypot(path[-1][0] - end_px[0], path[-1][1] - end_px[1]))
    return d0 <= tol and d1 <= tol, d0, d1


def all_free(path, grid) -> int:
    """Number of route points that are on an obstacle cell (0 = OK)."""
    return sum(int(grid[px_to_cell(p)]) != 0 for p in path)


def continuity_errors(path, grid) -> int:
    """Number of steps that jump more than one cell or cut a wall corner diagonally."""
    bad = 0
    for p, q in zip(path, path[1:]):
        (r0, c0), (r1, c1) = px_to_cell(p), px_to_cell(q)
        dr, dc = r1 - r0, c1 - c0
        if max(abs(dr), abs(dc)) != 1:
            bad += 1
        elif dr and dc and (grid[r0 + dr, c0] or grid[r0, c0 + dc]):
            bad += 1
    return bad


def zone_errors(path, box, cfg, maze: bool) -> int:
    """maze=True: points outside the red square. maze=False: points inside the maze interior."""
    x0, y0, x1, y1 = box
    if maze:
        return sum(not (x0 <= x <= x1 and y0 <= y <= y1) for x, y in path)
    m = _wall_band_px(cfg) + int(cfg["board"]["grid_cell_px"])
    return sum(x0 + m <= x <= x1 - m and y0 + m <= y <= y1 - m for x, y in path)


def path_length(path) -> float:
    p = np.asarray(path, float)
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


# ============================================================================ drawing
def draw(warped, maps, routes) -> np.ndarray:
    """routes: list of (path, color). Grey = forbidden in both grids."""
    vis = warped.copy()
    g, r = maps["grid"], maps["grid_return"]
    c = warped.shape[0] // g.shape[0]
    up = lambda a: cv2.resize(a.astype(np.uint8), (a.shape[1] * c, a.shape[0] * c), interpolation=cv2.INTER_NEAREST)
    blocked = (up(g) == 1) & (up(r) == 1)
    z = vis[:blocked.shape[0], :blocked.shape[1]]
    z[blocked] = np.clip(z[blocked] * 0.45 + 85, 0, 255).astype(np.uint8)
    for path, color in routes:
        for p, q in zip(path, path[1:]):
            cv2.line(vis, tuple(p), tuple(q), color, 3)
    for k, p in opening_letters(maps["openings"]).items():
        cv2.circle(vis, p, 8, (0, 0, 0), -1)
        cv2.circle(vis, p, 5, (255, 255, 255), -1)
        cv2.putText(vis, k, (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
        cv2.putText(vis, k, (p[0] + 9, p[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


# ============================================================================ test with a photo
class Report:
    def __init__(self):
        self.rows = []

    def check(self, name, ok, detail=""):
        self.rows.append(bool(ok))
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        return ok

    def summary(self) -> bool:
        print(f"\n{sum(self.rows)}/{len(self.rows)} checks passed.")
        return all(self.rows)


def check_route(rep: Report, title, grid, maps, a, b, cfg, maze: bool):
    """Checks 2-6 for one route. Returns the route ([] if none)."""
    letters = opening_letters(maps["openings"])
    print(f"\n{title}: {a} -> {b}")
    path = plan_route(grid, maps["openings"], a, b)
    if not rep.check("2. Route found", bool(path), f"{len(path)} points, {path_length(path):.0f} px" if path else "no path"):
        return []
    ok, d0, d1 = ends_ok(path, letters[a], letters[b], cfg)
    rep.check("3. Starts and ends at the gaps", ok, f"start {d0:.0f} px from {a}, end {d1:.0f} px from {b}")
    n = all_free(path, grid)
    rep.check("4. All points on free cells", n == 0, f"{n} points on obstacles")
    n = continuity_errors(path, grid)
    rep.check("5. Continuous, no corner cutting", n == 0, f"{n} bad steps")
    n = zone_errors(path, maps["box"], cfg, maze)
    rep.check("6. Stays in its zone", n == 0,
              f"{n} points {'outside the red square' if maze else 'inside the maze'}")
    return path


def run(args) -> bool:
    cfg = load_config()
    warped = cv2.imread(args.warped)
    if warped is None:
        sys.exit(f"Cannot open {args.warped}")
    rep = Report()
    start, end = args.start.upper(), args.end.upper()
    nxt = args.next.upper() if args.next else None
    print(f"Photo: {args.warped}\nwall_inflation_px={cfg['board']['wall_inflation_px']}  "
          f"return_inflation_px={cfg['board'].get('return_inflation_px', '-')}\n")

    try:
        maps = build_maps(warped, cfg)
    except (RuntimeError, ValueError) as e:
        rep.check("1. Map and letters", False, str(e))
        return rep.summary()
    letters = opening_letters(maps["openings"])
    wanted = [start, end] + ([nxt] if nxt else [])
    missing = [x for x in wanted if x not in letters]
    rep.check("1. Map and letters", not missing,
              f"gaps {', '.join(f'{k}{v}' for k, v in letters.items())}" + (f"; missing {missing}" if missing else ""))
    if missing:
        return rep.summary()

    routes = []
    path = check_route(rep, "MAZE route (grid)", maps["grid"], maps, start, end, cfg, maze=True)
    routes.append((path, MAZE_COLOR))
    if nxt:
        back = check_route(rep, "RETURN route (grid_return)", maps["grid_return"], maps, end, nxt, cfg, maze=False)
        routes.append((back, RETURN_COLOR))

    vis = draw(warped, maps, routes)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{time.strftime('%Y%m%d_%H%M%S')}_{Path(args.warped).stem}_route_{start}_{end}" + (f"_{nxt}" if nxt else "")
    cv2.imwrite(str(OUTPUT_DIR / f"{name}.png"), vis)
    print(f"\nImage: {OUTPUT_DIR / (name + '.png')}")
    ok = rep.summary()
    if not args.no_window:
        cv2.imshow("astar test (magenta = maze, orange = return) - any key", vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return ok


# ============================================================================ unittest (every pair)
@unittest.skipUnless(DEFAULT_PHOTO.exists(), f"{DEFAULT_PHOTO.name} not found")
class TestAstarAllPairs(unittest.TestCase):
    """Every pair of letters on the default warped photo, in the maze and in the return lane."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.maps = build_maps(cv2.imread(str(DEFAULT_PHOTO)), cls.cfg)
        cls.letters = opening_letters(cls.maps["openings"])

    def test_four_gaps(self):
        self.assertEqual(list(self.letters), ["A", "B", "C", "D"])

    def _check(self, grid, maze):
        for a in self.letters:
            for b in self.letters:
                if a == b:
                    continue
                with self.subTest(route=f"{a}->{b}", zone="maze" if maze else "return"):
                    path = plan_route(grid, self.maps["openings"], a, b)
                    self.assertTrue(path)
                    self.assertTrue(ends_ok(path, self.letters[a], self.letters[b], self.cfg)[0])
                    self.assertEqual(all_free(path, grid), 0)
                    self.assertEqual(continuity_errors(path, grid), 0)
                    self.assertEqual(zone_errors(path, self.maps["box"], self.cfg, maze), 0)

    def test_maze_routes(self):
        self._check(self.maps["grid"], maze=True)

    def test_return_routes(self):
        self._check(self.maps["grid_return"], maze=False)

    def test_letters_are_case_insensitive(self):
        self.assertEqual(plan_route(self.maps["grid"], self.maps["openings"], "a", "d"),
                         plan_route(self.maps["grid"], self.maps["openings"], "A", "D"))

    def test_bad_letters(self):
        with self.assertRaises(ValueError):
            plan_route(self.maps["grid"], self.maps["openings"], "A", "Z")
        with self.assertRaises(ValueError):
            plan_route(self.maps["grid"], self.maps["openings"], "B", "B")


def main():
    ap = argparse.ArgumentParser(description="astar test chained with map_builder on a warped photo")
    ap.add_argument("--warped", default=str(DEFAULT_PHOTO), help="warped image (640x661) from the homography")
    ap.add_argument("--start", default="A", help="start gap letter (from the hand module)")
    ap.add_argument("--end", default="D", help="end gap letter (from the hand module)")
    ap.add_argument("--next", default=None, help="next start letter: also tests the return route end -> next")
    ap.add_argument("--no-window", action="store_true", help="do not open the result window")
    sys.exit(0 if run(ap.parse_args()) else 1)


if __name__ == "__main__":
    main()
