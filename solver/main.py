"""Labyrinth solver: main program and state machine (docs/architecture.md, "Synchronized State
Machine").

    python solver/main.py                     # mode from settings.yaml (game.mode)
    python solver/main.py --mode select       # point at the entrance and the exit
    python solver/main.py --mode tour         # fixed tour a -> d -> b -> d -> c -> d -> a
    python solver/main.py --dry-run           # no Arduino: commands are only shown
    python solver/main.py --doors b,d         # select mode without pointing (testing)
    python solver/main.py --guide             # run the board placement guide first
    python solver/main.py --max-tilt 3        # cap the tilt (deg) for the first hardware tests

The board is assumed to be already placed and aligned when main.py starts. To place it, run the
tool first: python solver/vision/board_guide.py (or main.py --guide).

GAME MODES (game.mode)
  Doors: a, b, c at the front (canvas top, left to right) and d at the back (canvas bottom).
  Legs are MAZE (through the red maze, map_builder build_occupancy_grid) or RETURN (along the
  outer lane, build_return_grid):
    select  the user points at 2 doors (vision/door_selector.py): ENTRANCE and EXIT.
            The marble can be anywhere: if it is not at the ENTRANCE, a first "approach" leg
            takes it there from where it is (along the return lane, or through the maze if it
            is inside the maze away from the doors). Then ENTRANCE -> EXIT (maze). The game ends
            at the EXIT; R points at a new entrance and exit and the marble goes from that exit
            to the new entrance first.
    tour    the fixed route game.tour, by default a, d, b, d, c, d, a, legs alternating
            a->d maze, d->b return, b->d maze, d->c return, c->d maze, d->a return.
            The marble has to be placed at the first door.

STATES (PC side; the Arduino only knows if it is streaming, see firmware/src/main.cpp)
  INIT        camera + serial, platform level <0,0>, rectified image of the EMPTY board
              (no marble, SPACE) -> maze grid, return grid and the 4 doors.
  SELECT      route: pointing (select) or game.tour (tour). Every leg is planned with A*;
              if one has no path the route is rejected (FR-4.004) and SELECT starts again.
  WAIT_START  level heartbeats <0,0>. tour: the marble must be seen at the first door
              (FR-1.002). select: the marble must be seen anywhere (approach leg if needed).
              SPACE (or BTN_START from the Arduino) starts.
  PLAYING     maze leg. 30 Hz: homography -> warp -> track_ball -> get_next_target ->
              compute_tilt -> send_tilt. Replans when the marble leaves the path.
  RETURN      return leg, same loop on the return grid.
              A leg ends (then the next one starts, or END_GAME) when the marble
                - stays game.goal_hold_s within game.door_radius_px of the goal door, or
                - has already crossed that door into the zone of the next leg: out of the maze
                  square (red_corner_dst_px) at the end of a maze leg, into it at the end of a
                  return leg (the goal door must be the closest door).
              The next leg is planned from where the marble is. N ends the leg by hand.
              Marble not seen: the platform is levelled until it is seen again.
  END_GAME    level <0,0>, times per leg. R = play again (select: SELECT, tour: WAIT_START),
              Q = quit.
  Keys: Q quit (levels the platform first), ESC end the game, N next leg (testing).

HOW THE PARTS TALK (all in canvas px of the rectified 640x661 image, see docs/architecture.md)
  camera frame --apply_calibration/compute_homography/warp_board--> canvas
  canvas --track_ball--> (found, pos, vel) --get_next_target(path)--> target
  (pos, vel, target, dt) --compute_tilt--> (pitch, roll) deg --send_tilt--> "<p,r>" units
  The calls to the other modules are all in the "Interfaces" section below, so a change of
  signature in map_builder / astar / pid / serial_bridge only needs to be fixed there.

Every run writes a CSV in game.log_dir (FR-8.002): time, state, leg, marble, target, tilt, event.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")   # fast camera open (utils.py)
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from display import can_show_windows  # noqa: E402
from utils import load_config, open_camera  # noqa: E402
from vision import homography as hg  # noqa: E402
from vision import ball_tracker as bt  # noqa: E402
from vision import door_selector as ds  # noqa: E402
from vision import map_builder as mb  # noqa: E402
from planning import astar  # noqa: E402
from control import estimator, pid  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

INIT, SELECT, WAIT_START, PLAYING, RETURN, END_GAME = (
    "INIT", "SELECT", "WAIT_START", "PLAYING", "RETURN", "END_GAME")
MAZE, BACK = "maze", "return"          # leg kinds
KEY_ESC, KEY_SPACE = 27, 32

DEFAULTS = {
    "mode": "select",                  # select | tour
    "tour": ["a", "d", "b", "d", "c", "d", "a"],
    "start_tolerance_px": 40.0,        # marble this close to the first door to start
    "door_radius_px": 35.0,            # marble this close to the goal door ...
    "lane_door_px": 100.0,             # select: marble inside the maze but this close to a door
                                       # (along the corridor) still goes by the return lane
    "goal_hold_s": 0.3,                # ... for this long finishes the leg
    "replan_interval_s": 0.3,          # at most one replan every ...
    "reference_frames": 10,            # frames averaged for the empty board image
    "log_dir": "logs",
}


def game_cfg(config: dict) -> dict:
    out = dict(DEFAULTS)
    out.update(config.get("game", {}) or {})
    return out


# =============================================================================================
# Interfaces: the only place where main.py calls the planning / control / map modules
# =============================================================================================
def build_maps(reference: np.ndarray, config: dict) -> dict:
    """Maze grid, return grid and doors from the rectified EMPTY board."""
    grid = mb.build_occupancy_grid(reference, config)
    return {"grid": {MAZE: grid, BACK: mb.build_return_grid(reference, config)},
            "doors": dict(zip(ds.DOOR_LABELS, ds.door_positions(reference, config))),
            "maze_box": maze_box(config),
            "clearance_px": clearance(config)}


def maze_box(config: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of the red maze square on the canvas: the homography puts the red
    corners exactly on board.red_corner_dst_px."""
    pts = np.asarray(config["board"]["red_corner_dst_px"], dtype=float)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def plan_leg(grid: np.ndarray, doors: dict, start: str, goal: str, clearance_px: float = 0.0) -> list[tuple[int, int]]:
    """Door to door with astar.plan_route. Its letters A, B, C, D are the gaps in the order of
    the list it gets (top to bottom, left to right, like find_openings), which is the order of
    the doors a, b, c, d. The door positions come from door_selector.door_positions, which
    ignores false gaps (glare, shadows) that find_openings can add."""
    try:
        return astar.plan_route(grid, [doors[k] for k in ds.DOOR_LABELS], start, goal,
                                clearance_px=clearance_px)
    except ValueError as e:
        raise RouteError(str(e)) from e


def plan(grid: np.ndarray, start_px, goal_px, clearance_px: float = 0.0) -> list[tuple[int, int]]:
    """From any point (the marble) to a door: replanning."""
    return astar.plan_path(grid, start_px, goal_px, clearance_px=clearance_px)


def clearance(config: dict) -> float:
    return float(config["planning"].get("clearance_px", 0.0))


def next_reference(path, pos, config: dict) -> tuple[dict, bool]:
    """Lookahead target and speed along the path: straights without stopping, slower in corners."""
    return astar.path_reference(path, pos, config)


def tilt(pos, vel, ref: dict, dt: float, config: dict) -> tuple[float, float]:
    """PID output, already smoothed and rate-limited (control.output_tau_s, max_rate_deg_s)."""
    return pid.compute_tilt(pos, vel, ref["target"], dt, config, ref)


def ease_level(dt: float, config: dict) -> tuple[float, float]:
    """One step of a slow return to flat, at the same rate limit as the control."""
    estimator.lost(dt)
    return pid.smooth_output(0.0, 0.0, dt, config)


def reset_tilt() -> None:
    """The platform has just been levelled with <0,0>: the smoothing starts again from flat."""
    pid.reset_output()


def track(canvas: np.ndarray, valid_mask: np.ndarray, config: dict, t: float):
    return bt.track_ball(canvas, valid_mask, config, t)


def new_game_reset() -> None:
    pid.reset_pid()
    pid.reset_output()
    bt.reset_tracker()


# =============================================================================================
# Route
# =============================================================================================
class RouteError(ValueError):
    pass


@dataclass
class Leg:
    index: int
    kind: str                           # MAZE or BACK
    start: str                          # door labels
    goal: str
    start_px: tuple[int, int]
    goal_px: tuple[int, int]
    path: list = field(default_factory=list)
    t_start: float | None = None
    t_end: float | None = None

    @property
    def name(self) -> str:
        return f"{self.start}->{self.goal} ({self.kind})"


def build_route(labels: list[str], maps: dict) -> list[Leg]:
    """Legs between consecutive doors, alternating maze / return (the first one maze), each one
    planned with A*. Raises RouteError if a door is unknown, two consecutive doors are equal or a
    leg has no path."""
    labels = [str(x).strip().lower() for x in labels]
    if len(labels) < 2:
        raise RouteError("a route needs at least 2 doors")
    unknown = [x for x in labels if x not in maps["doors"]]
    if unknown:
        raise RouteError(f"unknown doors {unknown} (valid: {list(maps['doors'])})")
    legs = []
    for i, (a, b) in enumerate(zip(labels[:-1], labels[1:])):
        if a == b:
            raise RouteError(f"leg {i + 1}: door {a} twice in a row")
        kind = MAZE if i % 2 == 0 else BACK
        leg = Leg(i, kind, a, b, maps["doors"][a], maps["doors"][b])
        leg.path = plan_leg(maps["grid"][kind], maps["doors"], a, b, maps.get("clearance_px", 0.0))
        if not leg.path:
            raise RouteError(f"leg {i + 1} {leg.name}: no path")
        legs.append(leg)
    return legs


def path_length(path) -> float:
    return float(np.hypot(*np.diff(np.asarray(path, dtype=float).reshape(-1, 2), axis=0).T).sum())


def plan_from_marble(pos, leg: Leg, maps: dict, config: dict) -> list[tuple[int, int]]:
    """Path from the marble to the goal of `leg`. If the marble is on the other side of the maze
    wall, it goes through a door first: planning on the grid of the leg alone would begin on the
    other side and push the marble against the wall. A maze leg must enter by its start door; on
    the way back the marble can fall into the maze through any door, and leaves by the nearest
    one (the shortest total path could cross the maze instead of using the return lane)."""
    x0, y0, x1, y1 = maps["maze_box"]
    in_maze = x0 < pos[0] < x1 and y0 < pos[1] < y1
    c = clearance(config)
    if in_maze == (leg.kind == MAZE) or (leg.kind == MAZE and leg.start not in maps["doors"]):
        return plan(maps["grid"][leg.kind], pos, leg.goal_px, c)
    doors = [leg.start_px] if leg.kind == MAZE else list(maps["doors"].values())
    best, best_length = [], np.inf
    for door in doors:
        to_door = plan(maps["grid"][MAZE if in_maze else BACK], pos, door, c)
        rest = [door] if door == leg.goal_px else plan(maps["grid"][leg.kind], door, leg.goal_px, c)
        if to_door and rest:
            length = path_length(to_door)
            if length < best_length:
                best, best_length = to_door + rest[1:], length
    return best or plan(maps["grid"][leg.kind], pos, leg.goal_px, c)


def approach_leg(pos, goal: str, maps: dict, config: dict) -> Leg | None:
    """Leg from the marble position to door `goal`, or None if the marble is already there.
    Along the return lane, also when the marble has rolled a little into the maze through a door
    (less than game.lane_door_px of corridor); through the maze only if it is further inside.
    Raises RouteError if there is no path."""
    gc, doors = game_cfg(config), maps["doors"]
    gx, gy = doors[goal]
    if np.hypot(pos[0] - gx, pos[1] - gy) <= float(gc["start_tolerance_px"]):
        return None
    x0, y0, x1, y1 = maps["maze_box"]
    in_maze = x0 < pos[0] < x1 and y0 < pos[1] < y1
    kind = BACK
    if in_maze:                      # measured along the corridor: a door behind a wall is not near
        ways = [plan(maps["grid"][MAZE], pos, d, clearance(config)) for d in doors.values()]
        if min((path_length(w) for w in ways if w), default=np.inf) > float(gc["lane_door_px"]):
            kind = MAZE
    leg = Leg(0, kind, "here", goal, (int(pos[0]), int(pos[1])), doors[goal])
    leg.path = plan_from_marble(pos, leg, maps, config)
    if not leg.path:
        raise RouteError(f"no path from the marble to door {goal} ({kind})")
    return leg


# =============================================================================================
# Serial
# =============================================================================================
class DryRunBridge:
    """Same interface as comms.serial_bridge.SerialBridge, without hardware."""

    def __init__(self):
        self.sent: list[tuple[float, float]] = []
        self.rx: list[str] = []         # lines the tests want to "receive"

    def poll_rx(self) -> list[str]:
        lines, self.rx = self.rx, []
        return lines

    def send_tilt(self, pitch: float, roll: float) -> bool:
        self.sent.append((float(pitch), float(roll)))
        return True

    def close(self) -> None:
        pass


def open_bridge(config: dict, port: str | None):
    from comms.serial_bridge import SerialBridge
    s = config["serial"]
    return SerialBridge(port or s["port"], int(s["baud_rate"]), float(s["timeout_comm"]),
                        units_per_deg=float(s["units_per_deg"]),
                        units_per_deg_pitch=s.get("units_per_deg_pitch"),
                        units_per_deg_roll=s.get("units_per_deg_roll"))


# =============================================================================================
# Log
# =============================================================================================
class RunLog:
    """CSV with one row per frame and one per event (FR-8.002). path=None -> no file."""
    FIELDS = ["t", "state", "leg", "found", "x", "y", "vx", "vy", "tx", "ty", "pitch", "roll", "event"]

    def __init__(self, path: Path | None, echo: bool = True):
        self.path, self.echo = path, echo
        self.events: list[tuple[float, str]] = []
        self._f = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._f = open(path, "w", newline="", encoding="utf-8")
            self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
            self._w.writeheader()

    def row(self, **kw) -> None:
        if self._f is not None:
            self._w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in kw.items()})
            self._rows = getattr(self, "_rows", 0) + 1
            if self._rows % 30 == 0:
                self._f.flush()          # Ctrl+C must not leave an empty CSV

    def event(self, t: float, state: str, text: str) -> None:
        self.events.append((t, text))
        if self.echo:
            print(f"[{state:10s}] {text}")
        self.row(t=t, state=state, event=text)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None


# =============================================================================================
# Game: everything after INIT, one step() per frame (testable without camera)
# =============================================================================================
class Game:

    def __init__(self, config: dict, mode: str, bridge, maps: dict, log: RunLog | None = None):
        self.cfg, self.gc = config, game_cfg(config)
        if mode not in ("select", "tour"):
            raise ValueError(f"unknown mode {mode!r} (select | tour)")
        self.mode, self.bridge, self.maps = mode, bridge, maps
        self.log = log or RunLog(None, echo=False)
        self.valid_mask = bt.default_valid_mask(config)
        self.state = SELECT
        self.legs: list[Leg] = []
        self.leg_i = 0
        self.message = ""
        self.quit = False
        self.fps = 0.0                     # measured loop rate (HUD): the control needs ~30 Hz
        self.ball = (False, (0.0, 0.0), (0.0, 0.0))
        self.target = None
        self.command = (0.0, 0.0)
        self._t_prev = None
        self._in_goal_since = None
        self._last_replan = -1e9

    # ------------------------------------------------------------------ helpers
    @property
    def leg(self) -> Leg | None:
        return self.legs[self.leg_i] if self.legs and self.leg_i < len(self.legs) else None

    def goto(self, state: str, t: float, why: str = "") -> None:
        self.log.event(t, state, f"{self.state} -> {state}" + (f": {why}" if why else ""))
        self.state = state

    def level(self) -> None:
        self.command = (0.0, 0.0)
        reset_tilt()
        self.bridge.send_tilt(0.0, 0.0)

    def set_route(self, labels: list[str], t: float = 0.0) -> bool:
        """SELECT -> WAIT_START if the route is valid; stays in SELECT otherwise.
        select mode: labels = [entrance, exit]."""
        try:
            if self.mode == "select" and len(labels) != 2:
                raise RouteError(f"select mode needs 2 doors (entrance, exit), got {labels}")
            self.legs = build_route(labels, self.maps)
        except RouteError as e:
            self.message = f"route rejected: {e}"
            self.log.event(t, self.state, self.message)
            return False
        self.leg_i = 0
        self.message = "route " + " -> ".join(labels)
        new_game_reset()
        self.goto(WAIT_START, t, self.message)
        return True

    # ------------------------------------------------------------------ one frame
    def step(self, canvas: np.ndarray | None, t: float, key: int | None = None,
             rx: list[str] | None = None) -> None:
        """One loop iteration: canvas = rectified frame (None if the homography failed)."""
        rx = list(rx or []) + self.bridge.poll_rx()
        for line in rx:
            if line.startswith("E") or line.startswith("#"):
                self.log.event(t, self.state, f"arduino: {line}")
        start_pressed = key == KEY_SPACE or "BTN_START" in rx
        dt = 0.0 if self._t_prev is None else max(1e-3, t - self._t_prev)
        self._t_prev = t
        if dt > 0.0:
            self.fps = 1.0 / dt if self.fps == 0.0 else 0.9 * self.fps + 0.1 / dt

        if key in (ord("q"), ord("Q")):
            self.level()
            self.quit = True
            return
        if canvas is not None and self.state in (WAIT_START, PLAYING, RETURN):
            self.ball = track(canvas, self.valid_mask, self.cfg, t)

        if self.state == WAIT_START:
            self._wait_start(t, start_pressed, key)
        elif self.state in (PLAYING, RETURN):
            self._play(t, dt, key)
        elif self.state == END_GAME:
            self._end_game(t, key)
        else:                                   # SELECT: handled by the caller (run())
            self.level()

        if self.state == END_GAME:
            self.message = self._summary()
        found, pos, vel = self.ball
        self.log.row(t=t, state=self.state, leg=self.leg.name if self.leg else "", found=int(found),
                     x=pos[0], y=pos[1], vx=vel[0], vy=vel[1],
                     tx=self.target[0] if self.target else "", ty=self.target[1] if self.target else "",
                     pitch=self.command[0], roll=self.command[1])

    def _wait_start(self, t, start_pressed, key):
        if self.mode == "select":
            self._wait_start_anywhere(t, start_pressed, key)
            return
        self.level()
        found, pos, _ = self.ball
        start = self.legs[0]
        d = np.hypot(pos[0] - start.start_px[0], pos[1] - start.start_px[1]) if found else None
        on_start = d is not None and d <= float(self.gc["start_tolerance_px"])
        if not found:
            self.message = f"place the marble at door {start.start}"
        elif not on_start:
            self.message = f"marble {d:.0f} px from door {start.start}: move it there"
        else:
            self.message = f"marble at door {start.start}: SPACE to start"
        if key == KEY_ESC:
            self.goto(END_GAME, t, "cancelled")
        elif start_pressed and on_start:
            self.leg_i = 0
            self._start_leg(t)

    def _wait_start_anywhere(self, t, start_pressed, key):
        """select mode: the marble can be anywhere; it goes to the entrance first if needed."""
        self.level()
        found, pos, _ = self.ball
        entrance = self.legs[-1].start
        self.message = (f"SPACE to start: door {entrance} -> door {self.legs[-1].goal}" if found
                        else "place the marble on the board")
        if key == KEY_ESC:
            self.goto(END_GAME, t, "cancelled")
            return
        if not (start_pressed and found):
            return
        try:
            leg = approach_leg(pos, entrance, self.maps, self.cfg)
        except RouteError as e:
            self.message = str(e)
            self.log.event(t, self.state, self.message)
            return
        self.legs = ([leg] if leg else []) + [self.legs[-1]]
        for i, lg in enumerate(self.legs):
            lg.index = i
        self.leg_i = 0
        self._start_leg(t)

    def _start_leg(self, t):
        """Starts the current leg, planned from where the marble is now (if it is seen)."""
        leg = self.leg
        leg.t_start = t
        found, pos, _ = self.ball
        if found:
            leg.path = plan_from_marble(pos, leg, self.maps, self.cfg) or leg.path
        pid.reset_pid()
        self._in_goal_since = None
        self.goto(PLAYING if leg.kind == MAZE else RETURN, t, f"leg {leg.index + 1}/{len(self.legs)} {leg.name}")

    def _play(self, t, dt, key):
        leg = self.leg
        found, pos, vel = self.ball
        if key == KEY_ESC:
            self.level()
            self.goto(END_GAME, t, "aborted")
            return
        if key in (ord("n"), ord("N")):
            self._finish_leg(t, "by hand")
            return
        if not found:
            self.command = ease_level(dt, self.cfg)          # slowly back to flat
            self.bridge.send_tilt(*self.command)
            self._in_goal_since = None
            self.message = "marble lost: platform levelling until it is seen again"
            return

        done = self._leg_done(pos, t)
        if done:
            self._finish_leg(t, done)
            return

        ref, needs_replan = next_reference(leg.path, pos, self.cfg)
        if needs_replan and t - self._last_replan >= float(self.gc["replan_interval_s"]):
            self._last_replan = t
            path = plan_from_marble(pos, leg, self.maps, self.cfg)
            if path:
                leg.path = path
                ref, _ = next_reference(leg.path, pos, self.cfg)
                self.log.event(t, self.state, f"replanned ({len(path)} points)")
        self.target = ref["target"]
        self.command = tilt(pos, vel, ref, dt, self.cfg)
        self.bridge.send_tilt(*self.command)
        self.message = f"leg {leg.index + 1}/{len(self.legs)} {leg.name}"

    def _leg_done(self, pos, t) -> str:
        """Why the current leg is finished ("" if it is not)."""
        leg, doors = self.leg, self.maps["doors"]
        gx, gy = leg.goal_px
        if np.hypot(pos[0] - gx, pos[1] - gy) <= float(self.gc["door_radius_px"]):
            self._in_goal_since = t if self._in_goal_since is None else self._in_goal_since
            if t - self._in_goal_since >= float(self.gc["goal_hold_s"]):
                return f"at door {leg.goal}"
        else:
            self._in_goal_since = None
        nearest = min(doors, key=lambda k: np.hypot(pos[0] - doors[k][0], pos[1] - doors[k][1]))
        x0, y0, x1, y1 = self.maps["maze_box"]
        in_maze = x0 < pos[0] < x1 and y0 < pos[1] < y1
        if nearest == leg.goal and in_maze == (leg.kind == BACK):
            return f"through door {leg.goal} into the {'maze' if in_maze else 'return lane'}"
        return ""

    def _finish_leg(self, t, why: str = ""):
        leg = self.leg
        leg.t_end = t
        self.log.event(t, self.state, f"leg {leg.name} done in {leg.t_end - leg.t_start:.1f} s ({why})")
        self.leg_i += 1
        if self.leg_i >= len(self.legs):
            self.level()
            self.target = None
            self.goto(END_GAME, t, f"route done in {t - self.legs[0].t_start:.1f} s")
        else:
            self._start_leg(t)

    def _summary(self) -> str:
        done = [lg for lg in self.legs if lg.t_end is not None]
        return (f"{len(done)}/{len(self.legs)} legs  " +
                "  ".join(f"{lg.start}->{lg.goal} {lg.t_end - lg.t_start:.1f}s" for lg in done) +
                "   R again, Q quit")

    def _end_game(self, t, key):
        self.level()
        if key in (ord("r"), ord("R")):
            for lg in self.legs:
                lg.t_start = lg.t_end = None
            self.leg_i = 0
            self.target = None
            new_game_reset()
            if self.mode == "select":
                self.legs = []
                self.goto(SELECT, t, "new game")
            else:
                self.goto(WAIT_START, t, "new game")

    # ------------------------------------------------------------------ HUD
    def draw(self, canvas: np.ndarray) -> np.ndarray:
        """Telemetry HUD on the rectified image (FR-8.003)."""
        img = canvas.copy()
        for k, leg in enumerate(self.legs):
            if leg.path and len(leg.path) > 1:
                colour = (0, 200, 0) if leg.kind == MAZE else (255, 0, 255)
                cv2.polylines(img, [np.int32(leg.path)], False, colour, 3 if k == self.leg_i else 1)
        for label, (x, y) in self.maps["doors"].items():
            cv2.putText(img, label, (x - 7, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        found, pos, _ = self.ball
        if found:
            seen = bt.apparent_px(pos, self.cfg)         # on the marble as the camera sees it
            cv2.circle(img, (int(round(seen[0])), int(round(seen[1]))), int(self.cfg["board"]["ball_radius_px"]),
                       (0, 255, 255), 2, cv2.LINE_AA)
        if self.leg is not None and self.state in (PLAYING, RETURN):
            cv2.circle(img, self.leg.goal_px, int(self.gc["door_radius_px"]), (0, 0, 255), 2)
        if self.target is not None and self.state in (PLAYING, RETURN):
            cv2.drawMarker(img, tuple(int(v) for v in self.target), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        lines = [f"{self.state}  mode={self.mode}  pitch {self.command[0]:+.1f}  roll {self.command[1]:+.1f}"
                 f"  {self.fps:.0f} Hz",
                 self.message]
        for i, text in enumerate(lines):
            cv2.putText(img, text, (8, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, text, (8, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        return img


# =============================================================================================
# INIT and the live loop (camera)
# =============================================================================================
class Camera:
    """Camera frame -> rectified canvas (None if the board is not found)."""

    def __init__(self, config: dict, camera_id: int | None):
        self.cfg = config
        self.cap = open_camera(config, camera_id)

    def info(self, n: int = 30) -> str:
        """Real camera rate: 1280x720 without MJPG falls back to ~10 fps on USB 2."""
        c = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((c >> 8 * i) & 0xFF) for i in range(4)) if c > 0 else "?"
        fourcc = fourcc if fourcc.isprintable() and fourcc.strip() else "?"
        fourcc = f"{self.cap.getBackendName()}/{fourcc}"
        t = time.perf_counter()
        got = sum(1 for _ in range(n) if self.cap.read()[0])
        fps = got / max(1e-6, time.perf_counter() - t)
        return (f"camera {int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
                f" {fourcc}, {fps:.1f} fps measured")

    def canvas(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        frame = hg.apply_calibration(frame, self.cfg)
        try:
            return hg.warp_board(frame, hg.compute_homography(frame, self.cfg), self.cfg)
        except RuntimeError:
            return None

    def empty_board(self, n: int) -> np.ndarray:
        frames = [c for c in (self.canvas() for _ in range(n)) if c is not None]
        if not frames:
            raise RuntimeError("board not found")
        return ds.make_reference(frames)

    def release(self) -> None:
        self.cap.release()


def run_guide(cam: Camera, config: dict) -> bool:
    from vision import board_guide
    return board_guide.run_board_guide(cam.cap, config)


def wait_empty_board(cam: Camera, window: str) -> bool:
    """INIT: the maps need the board WITHOUT marble and hands. SPACE when it is empty."""
    first = True
    while True:
        canvas = cam.canvas()
        img = canvas.copy() if canvas is not None else np.zeros((661, 640, 3), np.uint8)
        text = ("Remove the marble and hands, SPACE to build the map, Q cancel"
                if canvas is not None else "Board not found")
        ready = canvas is not None and hg.orientation_confirmed()      # never build an upside-down map
        if canvas is not None and not ready:
            text = "Checking the board orientation (the 3 entrances must be visible)..."
        cv2.putText(img, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.imshow(window, img)
        if first:                                     # in front of the terminal
            cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
            print("INIT: remove the marble and hands, then SPACE in the 'labyrinth solver' window")
            first = False
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), KEY_ESC):
            return False
        if key == KEY_SPACE and ready:
            return True


def select_route(game: Game, cam: Camera, fixed: list[str] | None) -> bool:
    """SELECT state: returns False if the user cancelled."""
    while game.state == SELECT:
        if fixed is not None:
            labels = fixed
        elif game.mode == "tour":
            labels = list(game.gc["tour"])
        else:
            game.level()
            sel = ds.run_door_selection(cam.cap, game.cfg, n=2)
            if sel is None:
                return False
            labels = sel.labels
        if not game.set_route(labels, time.monotonic()) and (fixed is not None or game.mode == "tour"):
            return False                     # a fixed route that has no path will not change
    return True


def run(args) -> int:
    config = load_config()
    if args.max_tilt is not None:      # first hardware tests: cap the PID output
        config["control"]["max_tilt_deg"] = min(float(args.max_tilt),
                                                float(config["control"]["max_tilt_deg"]))
    gc = game_cfg(config)
    mode = args.mode or gc["mode"]
    fixed = [x for x in args.doors.split(",")] if args.doors else None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log = RunLog(REPO / gc["log_dir"] / f"run_{stamp}_{mode}.csv")
    bridge = DryRunBridge() if args.dry_run else open_bridge(config, args.port)
    cam = None
    window = "labyrinth solver"
    try:
        # ---------------- INIT
        log.event(0.0, INIT, f"mode {mode}, {'dry run' if args.dry_run else 'serial'}, "
                             f"max tilt {config['control']['max_tilt_deg']} deg, "
                             f"units_per_deg pitch {config['serial'].get('units_per_deg_pitch', config['serial']['units_per_deg'])}"
                             f" roll {config['serial'].get('units_per_deg_roll', config['serial']['units_per_deg'])}")
        bridge.send_tilt(0.0, 0.0)                           # level (FR-1.004)
        cam = Camera(config, args.camera)
        log.event(0.0, INIT, cam.info())
        if args.guide and not run_guide(cam, config):
            log.event(0.0, INIT, "placement cancelled")
            return 1
        hg.reset_homography()
        if not wait_empty_board(cam, window):
            log.event(0.0, INIT, "cancelled")
            return 1
        reference = cam.empty_board(int(gc["reference_frames"]))
        cv2.imwrite(str(log.path.with_name(log.path.stem + "_board.png")), reference)   # for debugging
        maps = build_maps(reference, config)
        log.event(0.0, INIT, f"doors {maps['doors']}")
        game = Game(config, mode, bridge, maps, log)

        # ---------------- main loop
        while not game.quit:
            if game.state == SELECT and not select_route(game, cam, fixed):
                break
            canvas = cam.canvas()
            key = cv2.waitKey(1) & 0xFF
            game.step(canvas, time.monotonic(), None if key == 255 else key)
            cv2.imshow(window, game.draw(canvas if canvas is not None else reference))
    finally:
        try:
            bridge.send_tilt(0.0, 0.0)
            bridge.close()
        finally:
            if cam is not None:
                cam.release()
            log.close()
            cv2.destroyAllWindows()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Labyrinth solver")
    parser.add_argument("--mode", choices=["select", "tour"], default=None, help="default: game.mode")
    parser.add_argument("--dry-run", action="store_true", help="no Arduino, commands only logged")
    parser.add_argument("--camera", type=int, default=None, help="camera id (default: settings.yaml)")
    parser.add_argument("--port", default=None, help="serial port (default: serial.port)")
    parser.add_argument("--doors", default=None, help="fixed route, e.g. a,d,c (no pointing)")
    parser.add_argument("--guide", action="store_true", help="run the board placement guide first")
    parser.add_argument("--max-tilt", type=float, default=None,
                        help="cap control.max_tilt_deg (deg) for this run, e.g. 3 for a first test")
    args = parser.parse_args()
    if not can_show_windows():
        print("main.py needs a screen. Without one use the web interface:  python solver/gui.py --host 0.0.0.0")
        return 1
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
