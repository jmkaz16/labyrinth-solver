"""Operational requirements - verification tests from the run logs of main.py (FR-8.002).

    OR-001  Marble detected in 100 % of the frames (nominal conditions)    T   TestOR001
    OR-002  >= 80 % success, >= 5 runs per start                          T   TestOR002

Both read the CSV logs written by main.py (logs/run_*.csv), so they need real runs with the camera
and the platform. Skipped if there are no logs.
    OR-001: frames while playing (states PLAYING, RETURN) with the marble found / all those frames.
        Pass: 100 %. The measured rate is always printed (overall and per log).
    OR-002: one game = from "-> PLAYING: leg 1/" to END_GAME. Start = start door of its first maze
        leg. Success = "route done"; aborted, cancelled or unfinished (log ends) = failure.
        Pass: >= MIN_RUNS_PER_START games from each start and success rate >= MIN_SUCCESS overall.
        The rate per start is printed too.

Evidence: tests/output/or/or_results.png (see README.md there).
Run (from any folder):
    python tests/test_or.py -v                        # every log in logs/
    python tests/test_or.py -v --logs D:/runs/day1    # another folder, or a list of CSV files
"""
import argparse
import csv
import os
import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
sys.path.insert(0, str(TESTS))
import test_fr002 as tfr2  # noqa: E402   (evidence helpers)

EVIDENCE_DIR = TESTS / "output" / "or"
PLAY_STATES = ("PLAYING", "RETURN")
STARTS = ("a", "b", "c")
MIN_DETECTION = 1.0       # OR-001
MIN_SUCCESS = 0.8         # OR-002
MIN_RUNS_PER_START = 5    # OR-002


def log_files() -> list[Path]:
    arg = os.environ.get("OR_LOGS", "")
    paths = [Path(p) for p in arg.split(os.pathsep) if p] or [REPO / "logs"]
    out = []
    for p in paths:
        out += sorted(p.glob("run_*.csv")) if p.is_dir() else [p] if p.exists() else []
    return out


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def detection(rows) -> tuple[int, int, list[str]]:
    """(frames with the marble found, frames while playing, times of the first misses)."""
    frames = [r for r in rows if r["state"] in PLAY_STATES and not r.get("event")]
    missed = [r["t"] for r in frames if r["found"] != "1"]
    return len(frames) - len(missed), len(frames), missed[:5]


def games(rows) -> list[dict]:
    """Games in a log: start door and result."""
    out, cur = [], None
    for r in rows:
        ev = r.get("event") or ""
        m = re.search(r"-> (?:PLAYING|RETURN): leg (\d+)/\d+ (\w+)->(\w+) \((\w+)\)", ev)
        if m:
            if m.group(1) == "1":
                if cur:
                    out.append(cur)
                cur = {"start": None, "result": "unfinished", "t": r["t"]}
            if cur and cur["start"] is None and m.group(4) == "maze":
                cur["start"] = m.group(2)
        elif cur and "-> END_GAME:" in ev:
            cur["result"] = "success" if "route done" in ev else ev.split("-> END_GAME:")[1].strip().split()[0]
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return out


def bars(title, items, limit, width=640, height=360) -> np.ndarray:
    """Bar chart: items = [(label, value 0..1, ok)], red line at limit."""
    img = np.full((height, width, 3), 255, np.uint8)
    x0, y0, x1, y1 = 60, 60, width - 20, height - 60
    yv = lambda v: int(y1 - v * (y1 - y0))
    cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    for v in (0, 0.5, 1):
        cv2.line(img, (x0, yv(v)), (x1, yv(v)), (220, 220, 220), 1)
        cv2.putText(img, f"{v:.0%}", (8, yv(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    w = (x1 - x0) / max(1, len(items))
    for i, (label, v, ok) in enumerate(items):
        a, b = int(x0 + i * w + 0.15 * w), int(x0 + (i + 0.85) * w)
        cv2.rectangle(img, (a, yv(v)), (b, y1), (60, 160, 60) if ok else (60, 60, 210), -1)
        cv2.putText(img, f"{v:.1%}", (a, yv(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        cv2.putText(img, label[:14], (a, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    cv2.line(img, (x0, yv(limit)), (x1, yv(limit)), (0, 0, 220), 2)
    return img


class ORCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = {p: read_rows(p) for p in log_files()}
        if not cls.logs:
            raise unittest.SkipTest("no run logs (logs/run_*.csv): run main.py with the camera first, or --logs")


class TestOR001(ORCase):
    """OR-001 Detection reliability: the marble is detected in every frame while playing."""

    def test_detection_rate(self):
        print("\n\nOR-001 marble detection while playing (PLAYING, RETURN)")
        found = total = 0
        items = []
        for p, rows in self.logs.items():
            f, n, missed = detection(rows)
            found, total = found + f, total + n
            if n:
                items.append((p.stem.replace("run_", ""), f / n, f == n))
                print(f"  {p.name}: {f}/{n} = {f / n:.2%}" + (f"  (first misses at t = {', '.join(missed)} s)" if missed else ""))
        rate = found / total if total else 0.0
        print(f"  [{'PASS' if total and rate >= MIN_DETECTION else 'FAIL'}] total {found}/{total} = {rate:.2%} "
              f"(criterion {MIN_DETECTION:.0%})")
        type(self).or001 = bars(f"OR-001 detection rate per log (total {rate:.2%})", items, MIN_DETECTION)
        self.assertGreater(total, 0, "no frames while playing in the logs")
        self.assertGreaterEqual(rate, MIN_DETECTION, f"detection rate {rate:.2%} ({total - found} frames missed)")


class TestOR002(ORCase):
    """OR-002 Task success rate: >= 80 % over >= 5 runs from each start."""

    def test_success_rate(self):
        per = defaultdict(lambda: [0, 0])
        other = defaultdict(int)
        for rows in self.logs.values():
            for g in games(rows):
                s = g["start"] or "?"
                per[s][1] += 1
                per[s][0] += g["result"] == "success"
                if g["result"] != "success":
                    other[g["result"]] += 1
        ok_n, n = sum(v[0] for v in per.values()), sum(v[1] for v in per.values())
        rate = ok_n / n if n else 0.0
        print("\n\nOR-002 success rate (games from the logs)")
        for s in sorted(per):
            k, m = per[s]
            print(f"  start {s}: {k}/{m} = {k / m:.0%}" + ("" if m >= MIN_RUNS_PER_START else f"  (< {MIN_RUNS_PER_START} runs)"))
        print(f"  failures: {dict(other) or '-'}")
        print(f"  [{'PASS' if n and rate >= MIN_SUCCESS else 'FAIL'}] total {ok_n}/{n} = {rate:.0%} (criterion {MIN_SUCCESS:.0%})")
        img = bars(f"OR-002 success rate per start (total {rate:.0%}, {n} games)",
                   [(f"{s} ({per[s][1]} runs)", per[s][0] / per[s][1], per[s][0] / per[s][1] >= MIN_SUCCESS)
                    for s in sorted(per)], MIN_SUCCESS)
        tfr2.EVIDENCE_DIR = EVIDENCE_DIR
        tiles = ([getattr(TestOR001, "or001")] if hasattr(TestOR001, "or001") else []) + [img]
        tfr2.save_grid("or_results", tiles, cols=len(tiles), scale=1.0,
                       title="Operational requirements from the run logs\nred line: criterion")
        for s in STARTS:
            with self.subTest(start=s):
                self.assertGreaterEqual(per[s][1], MIN_RUNS_PER_START, f"only {per[s][1]} games from {s}")
        self.assertGreaterEqual(rate, MIN_SUCCESS, f"success rate {rate:.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--logs", nargs="*", default=[], help="log folders or CSV files (default: logs/)")
    args, rest = ap.parse_known_args()
    os.environ["OR_LOGS"] = os.pathsep.join(args.logs)
    unittest.main(argv=[sys.argv[0]] + rest)
