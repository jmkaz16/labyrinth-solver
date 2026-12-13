"""Past runs, read from the CSV files that every game writes (logs/)."""
from __future__ import annotations

import csv
import re
from pathlib import Path

NAME = re.compile(r"^(run|demo)_(\d{8})_(\d{6})(?:_\d+)?_(select|tour)\.csv$")
LEG = re.compile(r"leg (\S+)->(\S+) \((\w+)\) done in ([\d.]+) s \((.*)\)")
DONE = re.compile(r"route done in ([\d.]+) s")
MAX_POINTS = 1500
_cache: dict[str, tuple[float, dict]] = {}


def _num(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return 0.0


def read_run(path: Path) -> dict:
    key, stamp = str(path), path.stat().st_mtime
    if key in _cache and _cache[key][0] == stamp:
        return _cache[key][1]
    m = NAME.match(path.name)
    legs, events, track, done, seen, frames = [], [], [], None, 0, 0
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            t = _num(r.get("t"))
            if r.get("event"):
                events.append([t, r.get("state", ""), r["event"]])
                if leg := LEG.search(r["event"]):
                    legs.append(dict(start=leg[1], goal=leg[2], kind=leg[3], s=float(leg[4]),
                                     by_hand=leg[5] == "by hand"))
                if d := DONE.search(r["event"]):
                    done = float(d[1])
            elif r.get("state") in ("PLAYING", "RETURN"):
                frames += 1
                if r.get("found") == "1":
                    seen += 1
                    track.append([t, _num(r["x"]), _num(r["y"]), _num(r["pitch"]), _num(r["roll"]),
                                  (_num(r["vx"]) ** 2 + _num(r["vy"]) ** 2) ** 0.5])
    track = track[::max(1, -(-len(track) // MAX_POINTS))]
    d = m[2]
    out = dict(name=path.name, demo=m[1] == "demo", mode=m[4], date=f"{d[:4]}-{d[4:6]}-{d[6:]}",
               time=f"{m[3][:2]}:{m[3][2:4]}", legs=legs, total_s=done, frames=frames,
               seen=round(100 * seen / frames, 1) if frames else None, events=events[-200:], track=track)
    _cache[key] = (stamp, out)
    return out


def list_runs(folder: Path, limit: int = 60) -> dict:
    """Newest first, only the runs where the marble was guided, and the best time of each leg
    (real runs with the demo ones apart)."""
    runs = []
    for p in sorted((p for p in folder.glob("*.csv") if NAME.match(p.name)),
                    key=lambda p: p.name.split("_", 1)[1], reverse=True):
        try:
            r = read_run(p)
        except (OSError, csv.Error, KeyError):
            continue
        if r["frames"]:
            runs.append({k: v for k, v in r.items() if k not in ("track", "events")})
    best: dict[str, dict] = {}
    for r in runs:
        for leg in r["legs"]:
            if r["demo"] or leg["by_hand"] or leg["start"] == "here":
                continue
            k = f"{leg['start']}→{leg['goal']} {leg['kind']}"
            if k not in best or leg["s"] < best[k]["s"]:
                best[k] = dict(s=leg["s"], run=r["name"])
    return dict(runs=runs[:limit], best=best, count=len(runs))
