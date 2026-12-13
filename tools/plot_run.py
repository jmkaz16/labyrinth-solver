"""Plots of one game log (logs/run_*.csv, written by solver/main.py).

    python tools/plot_run.py                 # newest log in logs/
    python tools/plot_run.py logs/run_X.csv  # a given log

Saves next to the log:
    <log>_time.png  commanded tilt, marble vs target position and distance to target over time
    <log>_xy.png    marble trajectory and targets on the board
and prints a short summary. Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "solver"))
from utils import load_config  # noqa: E402

PLAY = ("PLAYING", "RETURN")


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    frames = [r for r in rows if not r["event"]]
    events = [(num(r["t"]), r["state"], r["event"]) for r in rows if r["event"]]
    col = {k: np.array([num(r[k]) for r in frames]) for k in
           ("t", "found", "x", "y", "tx", "ty", "pitch", "roll")}
    col["state"] = np.array([r["state"] for r in frames])
    return col, events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", help="log CSV (default: newest logs/run_*.csv)")
    args = ap.parse_args()
    if args.log:
        path = Path(args.log)
    else:
        logs = sorted((REPO / "logs").glob("run_*.csv"), key=lambda p: p.stat().st_mtime)
        if not logs:
            sys.exit("No logs in logs/. Run solver/main.py first.")
        path = logs[-1]

    cfg = load_config()
    b = cfg["board"]
    ppm = float(np.ptp(np.asarray(b["aruco_dst_pts"], float)[:, 0]) / float(b["width_mm"]))
    max_tilt = float(cfg["control"]["max_tilt_deg"])

    c, events = load(path)
    play = np.isin(c["state"], PLAY)
    if not play.any():
        sys.exit(f"{path.name}: no PLAYING/RETURN frames.")
    t0 = c["t"][play][0]
    t = c["t"] - t0
    x, y, tx, ty = (c[k] / ppm for k in ("x", "y", "tx", "ty"))     # mm
    seen = play & (c["found"] == 1)
    dist = np.hypot(x - tx, y - ty)
    dist[~seen] = np.nan

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(t, c["pitch"], label="pitch")
    ax[0].plot(t, c["roll"], label="roll")
    for s in (-max_tilt, max_tilt):
        ax[0].axhline(s, color="k", ls=":", lw=0.8)
    ax[0].set_ylabel("commanded tilt (deg)")
    for v, tv, name in ((x, tx, "x"), (y, ty, "y")):
        ax[1].plot(t[seen], v[seen], label=f"marble {name}")
        ax[1].plot(t[seen], tv[seen], "--", label=f"target {name}")
    ax[1].set_ylabel("position (mm)")
    ax[2].plot(t, dist, color="tab:purple")
    ax[2].set_ylabel("marble to target (mm)")
    ax[2].ticklabel_format(axis="y", useOffset=False)
    ax[2].set_xlabel("time from start of play (s)")
    for a in ax:                      # events: replans (orange), leg changes and end (grey)
        for te, _, text in events:
            if "replanned" in text:
                a.axvline(te - t0, color="tab:orange", lw=1.2)
            elif "->" in text or "done" in text:
                a.axvline(te - t0, color="grey", ls="--", lw=0.8)
        a.grid(alpha=0.3)
    for a in ax[:2]:
        a.legend(loc="upper right", fontsize=8)
    ax[0].set_title(f"{path.name}   (orange: replans, grey: state/leg changes, dotted: max tilt)")
    fig.tight_layout()
    out_t = path.with_name(path.stem + "_time.png")
    fig.savefig(out_t, dpi=120)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(tx[seen], ty[seen], ".", ms=2, color="tab:orange", label="target")
    ax.plot(x[seen], y[seen], lw=1, color="tab:blue", label="marble")
    ax.set_xlim(0, float(b["width_mm"]))
    ax.set_ylim(float(b.get("height_mm", b["width_mm"])), 0)      # image axes: y down
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.legend()
    ax.set_title(path.name)
    fig.tight_layout()
    out_xy = path.with_name(path.stem + "_xy.png")
    fig.savefig(out_xy, dpi=120)

    tilt = np.hypot(c["pitch"], c["roll"])[play]
    done = [te for te, _, text in events if "route done" in text]
    print(f"Log: {path.name}")
    print(f"  play time:          {t[play][-1]:.1f} s" + ("  (route done)" if done else "  (route NOT done)"))
    print(f"  marble seen:        {100 * seen.sum() / play.sum():.1f} % of frames")
    print(f"  marble to target:   mean {np.nanmean(dist):.1f} mm, max {np.nanmax(dist):.1f} mm")
    print(f"  tilt at max:        {100 * np.mean(tilt >= 0.99 * max_tilt):.1f} % of frames (max {max_tilt} deg)")
    print(f"  replans:            {sum('replanned' in e[2] for e in events)}")
    print(f"Saved: {out_t}\n       {out_xy}")


if __name__ == "__main__":
    main()
