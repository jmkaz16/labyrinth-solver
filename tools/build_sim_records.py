"""The machine plays every Versus challenge in the simulation: solver/ui/machine_sim.json.

    python tools/build_sim_records.py            # about a minute, all the processors
    python tools/build_sim_records.py --tries 20

It is the real game (main.Game: tracker, A*, control and config/settings.yaml) with the marble of
solver/ui/demo.py, the same one that a person moves in the Versus screen. The fastest try of each
challenge is the time to beat, and its track is the ghost marble. Run it again after changing the
control or the simulated marble.
"""
import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "solver"))

import main as gm  # noqa: E402
from ui.demo import PHOTO, DemoWorld, demo_config, draw_board  # noqa: E402
from ui.versus import SIM_RECORDS, challenge_key  # noqa: E402
from utils import load_config  # noqa: E402

DT, LIMIT_S = 1 / 30, 240.0


class SimBridge(gm.DryRunBridge):
    """Degrees -> whole firmware units -> degrees, like the real link."""

    def __init__(self, config):
        super().__init__()
        s = config["serial"]
        self.k = float(s["units_per_deg_pitch"]), float(s["units_per_deg_roll"])
        self.tilt_xy = (0.0, 0.0)

    def send_tilt(self, pitch, roll):
        p, r = (max(-90, min(90, round(v * k))) for v, k in zip((-pitch, roll), self.k))
        self.tilt_xy = (r / self.k[1], p / self.k[0])
        return True


def play(job):
    labels, n = job
    config = demo_config(load_config())
    photo = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
    maps, world, bridge = gm.build_maps(photo, config), DemoWorld(config, photo), SimBridge(config)
    mode = "tour" if len(labels) > 2 else "select"
    game = gm.Game(config, mode, bridge, maps)
    if not game.set_route(list(labels), 0.0):
        return labels, None, game.message
    shift = np.random.default_rng(n).uniform(-6, 6, 2) if n else np.zeros(2)     # nobody places it twice the same
    world.place(*(np.array(maps["doors"][labels[0]]) + shift))
    t, track, t0 = 0.0, [], None
    while t < LIMIT_S:
        t += DT
        world.step(DT, bridge.tilt_xy)
        game.step(draw_board(photo, world.pos, config), t, gm.KEY_SPACE if t > 1.0 and t0 is None else None)
        if t0 is None and game.state in (gm.PLAYING, gm.RETURN):
            t0 = t
        if t0 is not None:
            track.append([round(t - t0, 2), round(float(world.pos[0]), 1), round(float(world.pos[1]), 1)])
        if game.state == gm.END_GAME:
            break
    if game.leg is not None or len(game.legs) != len(labels) - 1:
        return labels, None, "not finished"
    legs = [dict(start=lg.start, goal=lg.goal, kind=lg.kind, s=round(lg.t_end - lg.t_start, 2)) for lg in game.legs]
    return labels, dict(total=round(t - t0, 2), legs=legs, track=track[::3] + track[-1:]), ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tries", type=int, default=8)
    args = ap.parse_args()
    config = demo_config(load_config())
    photo = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
    maps = gm.build_maps(photo, config)
    routes = [tuple(gm.game_cfg(config)["tour"])] + list(itertools.permutations("abcd", 2))
    best, t = {}, time.time()
    with ProcessPoolExecutor() as pool:
        for labels, run, why in pool.map(play, [(r, n) for r in routes for n in range(args.tries)]):
            key = challenge_key(labels)
            print(f"{key:15s} {run['total'] if run else why}", flush=True)
            if run and (key not in best or run["total"] < best[key]["total"]):
                best[key] = run
    missing = [challenge_key(r) for r in routes if challenge_key(r) not in best]
    data = dict(doors={k: [int(x) for x in v] for k, v in maps["doors"].items()},
                maze_box=list(maps["maze_box"]), records=best)
    SIM_RECORDS.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{len(best)} challenges in {time.time() - t:.0f} s. Missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
