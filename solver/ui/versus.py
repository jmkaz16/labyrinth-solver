"""Versus: a person moves the marble and tries to beat the time of the machine.

One Attempt is one try at a challenge (the tour, or entrance -> exit), on the real platform or in
the simulation. It only knows doors and times: the best route is never shown. The engine gives it
the marble seen by the camera, or lets it move the simulated one, and sends its tilt.

    WAIT      the marble is not at the first door yet, or Start has not been pressed
    COUNT     3, 2, 1
    RUN       the clock runs and the person tilts
    DONE      last door reached
    VOID      stopped, or the marble was out of sight for too long
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import main as gm
from ui import history

WAIT, COUNT, RUN, DONE, VOID = "WAIT", "COUNT", "RUN", "DONE", "VOID"
SIM_RECORDS = Path(__file__).with_name("machine_sim.json")     # tools/build_sim_records.py
COUNT_S = 3.0
LOST_S = 2.0                     # on the real board: a hand on the marble, or the marble on the floor
HOLD_S = 1.0                     # the camera misses some frames: they do not cancel the countdown
INPUT_S = 0.5                    # without news from the page the platform goes flat
KEY_RATE, RELEASE_RATE = 9.0, 30.0    # deg/s: a short press is a small tilt
PAD_DEAD, PAD_CURVE = 0.12, 1.6       # fine control near the centre of the stick


def challenge_key(labels) -> str:
    return "-".join(labels)


def load_sim() -> dict:
    """{doors, maze_box, records: {key: {total, legs, track}}}"""
    return json.loads(SIM_RECORDS.read_text(encoding="utf-8"))


def real_records(folder: Path, tour: list[str]) -> dict:
    """Best times of the machine on the real platform, from the logs of its games."""
    runs = history.list_runs(folder, limit=10**6)
    out = {}
    for name, best in runs["best"].items():
        doors, kind = name.split(" ")
        if kind == gm.MAZE:
            a, b = doors.split("→")
            out[challenge_key((a, b))] = dict(total=best["s"], legs=[dict(start=a, goal=b, kind=kind, s=best["s"])])
    for r in runs["runs"]:
        legs = r["legs"]
        if r["demo"] or r["total_s"] is None or not legs or any(lg["by_hand"] for lg in legs):
            continue
        if [legs[0]["start"], *(lg["goal"] for lg in legs)] == list(tour):
            key = challenge_key(tour)
            if key not in out or r["total_s"] < out[key]["total"]:
                out[key] = dict(total=r["total_s"], legs=legs)
    return out


@dataclass
class Leg:
    start: str
    goal: str
    kind: str
    goal_px: tuple
    s: float | None = None


class Attempt:
    _leg_done = gm.Game._leg_done            # the same rule that ends the legs of the machine

    def __init__(self, labels: list[str], where: str, maps: dict, config: dict, record: dict | None, world=None):
        self.labels, self.where, self.maps, self.world = labels, where, maps, world
        self.gc, self.record = gm.game_cfg(config), record
        self.limit = float(config["control"]["max_tilt_deg"])
        self.legs = [Leg(a, b, gm.MAZE if i % 2 == 0 else gm.BACK, maps["doors"][b])
                     for i, (a, b) in enumerate(zip(labels[:-1], labels[1:]))]
        self.state, self.why, self.leg_i = WAIT, "", 0
        self.t0 = self.t_leg = self.t_count = self.t_end = None
        self.ball, self.t_seen, self.t = None, None, None
        self.keys, self.keys_t, self.keys_n = (0.0, 0.0), -1e9, -1.0
        self.stick: tuple[float, float] | None = None       # None = keyboard
        self.tilt = np.zeros(2)                             # deg that push the marble to +x, +y
        self._in_goal_since = self._side = None
        self._t_home = -1e9                                 # last time seen at the first door
        if world is not None:
            world.reset()
            world.place(*maps["doors"][labels[0]])

    # ------------------------------------------------------------------ what the person does
    def set_keys(self, x: float, y: float, n: float, t: float) -> None:
        """n grows: two requests can arrive in the wrong order."""
        if n > self.keys_n:
            self.keys, self.keys_t, self.keys_n = (x, y), t, n

    def set_stick(self, report: dict | None) -> bool:
        """Left stick and D-pad of the gamepad. Returns True while START is pressed."""
        if not report or not report["link"]:
            self.stick = (0.0, 0.0)
            return False
        b, v = report["buttons"], np.array(report["left"], dtype=float) / 127
        size = float(np.hypot(*v))
        if size <= PAD_DEAD:
            v = np.zeros(2)
        else:
            v *= min(1.0, (size - PAD_DEAD) / (1 - PAD_DEAD)) ** PAD_CURVE / size
        v += 0.35 * np.array([("right" in b) - ("left" in b), ("down" in b) - ("up" in b)], dtype=float)
        self.stick = tuple(np.clip(v, -1, 1))
        return "start" in b

    def start(self, t: float) -> str:
        """Returns why it cannot start, or ""."""
        if self.state != WAIT:
            return "The attempt has already started"
        if not self.at_start:
            return f"Place the marble at door {self.labels[0]}"
        self.state, self.t_count, self.why = COUNT, t, ""
        return ""

    def stop(self, why: str, t: float) -> None:
        if self.state in (WAIT, COUNT, RUN):
            self.state, self.why, self.t_end = VOID, why, t
        self.tilt[:] = 0

    # ------------------------------------------------------------------ state
    @property
    def moving(self) -> bool:
        return self.state in (COUNT, RUN)

    @property
    def leg(self) -> Leg | None:
        return self.legs[self.leg_i] if self.leg_i < len(self.legs) else None

    @property
    def at_start(self) -> bool:
        if self.ball is None:
            return self.t is not None and self.t - self._t_home < HOLD_S
        x, y = self.maps["doors"][self.labels[0]]
        return np.hypot(self.ball[0] - x, self.ball[1] - y) <= self.gc["start_tolerance_px"]

    @property
    def command(self) -> tuple[float, float]:
        """(pitch, roll) for send_tilt."""
        return -float(self.tilt[1]), float(self.tilt[0])

    def _move(self, dt: float, t: float) -> None:
        if self.stick is not None:
            self.tilt = self.limit * np.array(self.stick)
            return
        goal = self.limit * np.array(self.keys if t - self.keys_t < INPUT_S else (0.0, 0.0))
        for i in (0, 1):                     # grows slowly while the key is held, goes back fast
            rate = KEY_RATE if goal[i] * self.tilt[i] >= 0 and abs(goal[i]) > abs(self.tilt[i]) else RELEASE_RATE
            self.tilt[i] += np.clip(goal[i] - self.tilt[i], -rate * dt, rate * dt)

    def step(self, t: float, ball=None) -> None:
        """ball: canvas px seen by the camera, or None (real board). The simulation moves its own."""
        dt = 0.0 if self.t is None else min(0.1, t - self.t)
        self.t = t
        if self.state == RUN:
            self._move(dt, t)
        else:
            self.tilt[:] = 0
        if self.world is not None:
            if self.moving:                  # it waits still at the door
                if self.state == RUN:
                    self.world.step(dt, self.tilt)
            elif self.state == DONE:
                self.world.step(dt, (0.0, 0.0))
            ball = self.world.pos
        self.ball = None if ball is None else (float(ball[0]), float(ball[1]))
        if self.ball is not None:
            self.t_seen = t
            if self.at_start:
                self._t_home = t
        if self.state == COUNT:
            ready = t - self.t_count >= COUNT_S
            if t - self._t_home >= HOLD_S or (ready and not self.at_start):
                self.state = WAIT
                self.why = "The camera stopped seeing the marble" if self.ball is None else "The marble left the door"
            elif ready:
                self.state, self.t0, self.t_leg, self.t_seen = RUN, t, t, t
        elif self.state == RUN:
            if self.ball is None:
                self._in_goal_since = None
                if t - self.t_seen > LOST_S:
                    self.stop(f"The marble was out of sight for more than {LOST_S:.0f} s", t)
                return
            self._judge(self.ball, t)

    def _judge(self, pos, t: float) -> None:
        doors, (x0, y0, x1, y1) = self.maps["doors"], self.maps["maze_box"]
        if min(np.hypot(pos[0] - x, pos[1] - y) for x, y in doors.values()) > self.gc["door_radius_px"]:
            self._side = gm.MAZE if x0 < pos[0] < x1 and y0 < pos[1] < y1 else gm.BACK
        # a maze leg is not won by rolling around the maze, nor a return leg by crossing it
        if not self._leg_done(pos, t) or self._side != self.leg.kind:
            return
        self.leg.s = t - self.t_leg
        self.leg_i, self.t_leg, self._in_goal_since = self.leg_i + 1, t, None
        if self.leg is None:
            self.state, self.t_end = DONE, t
            self.tilt[:] = 0

    # ------------------------------------------------------------------ for the page
    def ghost(self, t: float) -> list[float] | None:
        """Where the marble of the machine was at this moment of its record (simulation)."""
        track = (self.record or {}).get("track")
        if not track:
            return None
        s = 0.0 if self.t0 is None else (self.t_end or t) - self.t0
        ts = [p[0] for p in track]
        return [round(float(np.interp(s, ts, [p[k] for p in track])), 1) for k in (1, 2)]

    def view(self, t: float) -> dict:
        r = self.record
        clock = None if self.t0 is None else (self.t_end or t) - self.t0
        return dict(
            state=self.state, where=self.where, labels=self.labels, why=self.why, leg=self.leg_i,
            legs=[dict(start=lg.start, goal=lg.goal, kind=lg.kind, s=None if lg.s is None else round(lg.s, 2))
                  for lg in self.legs],
            clock=None if clock is None else round(clock, 2),
            count=None if self.state != COUNT else max(1, int(np.ceil(COUNT_S - (t - self.t_count)))),
            at_start=bool(self.at_start), lost=self.state == RUN and self.ball is None,
            ball=None if self.ball is None else [round(v, 1) for v in self.ball],
            tilt=[round(float(v), 2) for v in self.tilt], limit=self.limit,
            ghost=self.ghost(t) if self.world is not None else None,
            record=None if r is None else dict(total=r["total"], legs=[lg["s"] for lg in r["legs"]]),
            win=None if self.state != DONE or r is None else clock < r["total"])
