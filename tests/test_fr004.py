"""FR-004 Route determination - verification tests on the camera image of the real maze.

System requirements and verification method:
    FR-4.001  Internal or external route                       D       no test here (demonstration)
    FR-4.002  Graph-search planning in less than 5 s           T       TestFR4002
    FR-4.003  Route as an ordered list of waypoints            A/T     TestFR4003
    FR-4.004  Reject invalid routes and tell the user          T       TestFR4004

Board: the empty board seen by the camera (main.Camera, 10 frames averaged; needs --live).
Checks reused from tests/test_astar.py.
    FR-4.002: astar.plan_route from every start (a, b, c) to the exit d through the maze and back
        along the return lane, N_RUNS times each. Pass: every run < MAX_PLAN_S.
    FR-4.003: the same routes: every waypoint on a free cell, consecutive waypoints are neighbours
        (ordered, no wall corner cut), first waypoint at the start gap and last at the goal gap,
        maze routes inside the maze and return routes outside it.
    FR-4.004: invalid routes given to main.Game.set_route (unknown door, same door twice, one door,
        goal or start closed by a wall, return lane cut). Pass: 100 % rejected, game stays in
        SELECT, message "route rejected: ..." shown and logged. The same valid routes on the clean
        board must be accepted (control).

Evidence: tests/output/fr004/ (see README.md there).
Run (from any folder): python tests/test_fr004.py -v --live [--camera 1]
"""
import argparse
import os
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
for p in (TESTS.parent / "solver", TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main as game_main  # noqa: E402
import test_astar as ta  # noqa: E402     (route checks)
import test_fr002 as tfr2  # noqa: E402   (real maze texture, evidence helpers)
from planning.astar import opening_letters, plan_route  # noqa: E402
from utils import load_config  # noqa: E402
from vision.map_builder import _wall_band_px  # noqa: E402

EVIDENCE_DIR = TESTS / "output" / "fr004"
N_RUNS = 10              # FR-4.002 repetitions per route
MAX_PLAN_S = 5.0         # FR-4.002
STARTS, EXIT = ("A", "B", "C"), "D"     # astar letters = doors a, b, c (front) and d (back)


def save(name, tiles, title):
    tfr2.EVIDENCE_DIR = EVIDENCE_DIR                      # reuse the FR-002 grid writer here
    return tfr2.save_grid(name, tiles, cols=len(tiles) if len(tiles) < 4 else 3, title=title, scale=0.6)


def routes(maps):
    """(name, grid, start, goal, maze?) of a game: start -> exit (maze) and exit -> start (return)."""
    return ([(f"{s}->{EXIT} maze", maps["grid"], s, EXIT, True) for s in STARTS] +
            [(f"{EXIT}->{s} return", maps["grid_return"], EXIT, s, False) for s in STARTS])


_BOARD = {}


def camera_board(cfg) -> np.ndarray:
    """Empty board from the camera, taken once for all the FR-004 tests."""
    if os.environ.get("FR004_LIVE") != "1":
        raise unittest.SkipTest("needs the camera: run with --live")
    if "img" not in _BOARD:
        print("\n\nFR-004: empty board (no marble, no hands). Starting in 5 s...")
        time.sleep(5)
        cam_id = os.environ.get("FR004_CAMERA", "")
        cam = game_main.Camera(cfg, int(cam_id) if cam_id else None)
        try:
            _BOARD["img"] = cam.empty_board(10)
        finally:
            cam.release()
    return _BOARD["img"].copy()


class FR004Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.board = camera_board(cls.cfg)
        cls.maps = ta.build_maps(cls.board, cls.cfg)
        cls.letters = opening_letters(cls.maps["openings"])


class TestFR4002(FR004Case):
    """FR-4.002 Path planning with a graph search in less than 5 s."""

    def test_planning_time(self):
        print(f"\n\nFR-4.002 planning time, {N_RUNS} runs per route (limit {MAX_PLAN_S} s)")
        for name, grid, a, b, _ in routes(self.maps):
            times = []
            for _ in range(N_RUNS):
                t0 = time.perf_counter()
                path = plan_route(grid, self.maps["openings"], a, b)
                times.append(time.perf_counter() - t0)
            print(f"  [{'PASS' if path and max(times) < MAX_PLAN_S else 'FAIL'}] {name:<12} "
                  f"mean {1000 * np.mean(times):6.1f} ms  max {1000 * max(times):6.1f} ms")
            with self.subTest(route=name):
                self.assertTrue(path)
                self.assertLess(max(times), MAX_PLAN_S)


class TestFR4003(FR004Case):
    """FR-4.003 Waypoint generation: an ordered list of waypoints in free corridors."""

    def test_waypoints(self):
        print("\n\nFR-4.003 waypoints (free cells, continuous and ordered, ends at the gaps, right zone)")
        drawn = {True: [], False: []}
        for name, grid, a, b, maze in routes(self.maps):
            path = plan_route(grid, self.maps["openings"], a, b)
            ends = ta.ends_ok(path, self.letters[a], self.letters[b], self.cfg)[0] if path else False
            bad = (ta.all_free(path, grid), ta.continuity_errors(path, grid),
                   ta.zone_errors(path, self.maps["box"], self.cfg, maze)) if path else (1, 1, 1)
            ok = bool(path) and ends and bad == (0, 0, 0)
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<12} {len(path):3d} waypoints, ends at the gaps {ends}, "
                  f"on walls {bad[0]}, jumps/corner cuts {bad[1]}, out of zone {bad[2]}")
            drawn[maze].append((path, (255, 0, 255) if maze else (0, 140, 255)))
            with self.subTest(route=name):
                self.assertTrue(path)
                self.assertTrue(ends, "route does not start/end at the gaps")
                self.assertEqual(bad, (0, 0, 0), "waypoints on walls / not continuous / out of zone")
        save("fr4003_waypoints",
             [tfr2.header(ta.draw(self.board, self.maps, drawn[m]), title, True)
              for m, title in ((True, "maze: a, b, c -> d"), (False, "return lane: d -> a, b, c"))],
             "FR-4.003 - routes as ordered waypoints on free cells\n"
             "magenta: maze routes, orange: return routes, grey: blocked in both grids")


# --------------------------------------------------------------------------- FR-4.004
def paint_walls(board, cfg, lines, colour) -> np.ndarray:
    """Draws extra walls (wall thickness) on the rectified board."""
    img = board.copy()
    for p, q in lines:
        cv2.line(img, p, q, colour, _wall_band_px(cfg))
    return img


def blocked_boards(board, cfg, doors) -> dict:
    """name -> (board with an extra wall, routes that must be rejected, wall lines drawn)."""
    red = tuple(int(v) for v in np.median(board[cv2.inRange(cv2.cvtColor(board, cv2.COLOR_BGR2HSV),
                                                            (0, 120, 120), (10, 255, 255)) > 0], axis=0))
    blue = (150, 40, 20)
    cap = lambda d, s: [((d[0] - 45, d[1] + s * 50), (d[0] + 45, d[1] + s * 50)),   # wall in front of a door
                        ((d[0] - 45, d[1]), (d[0] - 45, d[1] + s * 50)),
                        ((d[0] + 45, d[1]), (d[0] + 45, d[1] + s * 50))]
    x0 = int(cfg["board"]["red_corner_dst_px"][0][0])
    lane = [((22, 330), (x0 - 4, 330))]                                              # cut the left lane
    return {"exit d closed": (cap(doors["d"], -1), red, [["a", "d"], ["b", "d"], ["c", "d"]]),
            "start a closed": (cap(doors["a"], +1), red, [["a", "d"]]),
            "return lane cut": (lane, blue, [["a", "d", "b"], ["c", "d", "a"]])}


class TestFR4004(FR004Case):
    """FR-4.004 Route validation: invalid routes are rejected and the user is told."""

    def try_route(self, maps, labels):
        log = game_main.RunLog(None, echo=False)
        game = game_main.Game(self.cfg, "tour", game_main.DryRunBridge(), maps, log)
        ok = game.set_route(labels)
        return ok, game.state, game.message, [e for _, e in log.events]

    def test_invalid_routes_rejected(self):
        clean = game_main.build_maps(self.board, self.cfg)
        cases = [("unknown door", clean, ["a", "x"], None), ("same door twice", clean, ["a", "a"], None),
                 ("one door only", clean, ["a"], None)]
        tiles = []
        for name, (lines, colour, labels_list) in blocked_boards(self.board, self.cfg, clean["doors"]).items():
            img = paint_walls(self.board, self.cfg, lines, colour)
            maps = game_main.build_maps(img, self.cfg)
            cases += [(f"{name}: {'-'.join(lab)}", maps, lab, clean) for lab in labels_list]
            res = [self.try_route(maps, lab)[0] for lab in labels_list]
            vis = img.copy()
            for p, q in lines:
                cv2.line(vis, p, q, (0, 255, 255), 3)
            tiles.append(tfr2.header(vis, f"{name}: {', '.join('-'.join(x) for x in labels_list)} "
                                          f"{'all rejected' if not any(res) else 'ACCEPTED'}", not any(res)))
        print("\n\nFR-4.004 invalid routes (must be rejected with a message)")
        for name, maps, labels, control in cases:
            ok, state, msg, events = self.try_route(maps, labels)
            good = (not ok and state == game_main.SELECT and msg.startswith("route rejected")
                    and any("route rejected" in e for e in events))
            ctrl = self.try_route(control, labels)[0] if control is not None else None
            print(f"  [{'PASS' if good else 'FAIL'}] {name:<28} -> {msg}"
                  + ("" if ctrl is None else f"   (clean board: {'accepted' if ctrl else 'REJECTED'})"))
            with self.subTest(case=name):
                self.assertFalse(ok, "invalid route accepted")
                self.assertEqual(state, game_main.SELECT)
                self.assertTrue(msg.startswith("route rejected"), msg)
                self.assertTrue(any("route rejected" in e for e in events), "not logged")
                if control is not None:
                    self.assertTrue(ctrl, "control: the same route on the clean board must be accepted")
        save("fr4004_invalid_routes", tiles,
             "FR-4.004 - routes made impossible on purpose must be rejected\n"
             "yellow: extra wall drawn on the real maze (red) or across the return lane (blue)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--live", action="store_true", help="use the camera (required)")
    ap.add_argument("--camera", default="", help="camera id (default: settings.yaml)")
    args, rest = ap.parse_known_args()
    os.environ.update(FR004_LIVE="1" if args.live else "0", FR004_CAMERA=args.camera)
    unittest.main(argv=[sys.argv[0]] + rest)
