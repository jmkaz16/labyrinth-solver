"""The loop behind the GUI: one thread owns the camera images, the game and the serial link.

Everything that the web page asks for arrives through call(), and is executed inside the loop,
between two frames. So the game and the manual control can never send commands at the same time:
`screen` says who owns the platform ("platform" = manual control, the others = game).

The game itself is main.Game, the same one as python solver/main.py: here it only receives the
frames and the keys (SPACE, ESC, N) that the buttons stand for.
"""
from __future__ import annotations

import copy
import queue
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import cv2
import numpy as np

import main as gm
from display import NO_WINDOWS, can_show_windows
from ui import firmware_model, jobs, options, versus
from ui.demo import PHOTO, DemoCamera, DemoWorld, demo_config
from ui.link import PlatformLink, list_ports
from utils import load_config, open_camera
from vision import ball_tracker as bt
from vision import board_guide as bg
from vision import door_selector as ds
from vision import homography as hg

SCREENS = ("play", "versus", "setup", "platform", "lab")
CAMERA_SILENT_S = 0.6            # without images for this long the game is stopped
MIN_FPS = 24.0
GUIDE_SIZE = (960, 540)          # placement view sent to the page


class CommandError(Exception):
    """Something the user asked for cannot be done now; the text is shown in the page."""


class CameraThread:
    """Reads the camera all the time and keeps the newest image."""

    def __init__(self, cap, name: str):
        self.cap, self.name = cap, name
        self.frame, self.seq, self.t = None, 0, time.monotonic()
        self.fps = 0.0
        self.error: str | None = None
        self._cond = threading.Condition()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fails, last = 0, None
        while self._run:
            try:
                ok, frame = self.cap.read()
            except Exception as e:
                self.error = str(e) or type(e).__name__
                return
            if not ok:
                fails += 1
                if fails > 30:
                    self.error = "the camera stopped sending images"
                    return
                time.sleep(0.02)
                continue
            now, fails = time.monotonic(), 0
            if last is not None:
                rate = 1 / max(1e-3, now - last)
                self.fps = rate if self.fps == 0 else 0.95 * self.fps + 0.05 * rate
            last = now
            with self._cond:
                self.frame, self.seq, self.t = frame, self.seq + 1, now
                self._cond.notify_all()

    def wait(self, seq: int, timeout: float):
        with self._cond:
            self._cond.wait_for(lambda: self.seq != seq, timeout)
            return self.seq, self.frame

    def close(self):
        self._run = False
        self._thread.join(2.0)
        self.cap.release()


class Engine:

    def __init__(self, log_dir: Path | None = None, overrides_path: Path | None = None):
        self.defaults = load_config()
        self.overrides_path = overrides_path
        self.overrides = options.load_overrides(overrides_path)
        self.log_dir = log_dir or gm.REPO / gm.game_cfg(self.defaults)["log_dir"]
        self.camera: CameraThread | None = None
        self.camera_status, self.camera_error = "off", ""
        self.demo = False
        self.cfg = self._config()
        self.link = PlatformLink(self.cfg, None, demo=True)      # until a port is chosen
        self.ports: list[dict] = []
        self._ports_t = -1e9

        self.screen = "play"
        self.maps: dict | None = None
        self.reference: np.ndarray | None = None
        self.map_version = 0
        self.map_error = ""
        self.guide_on, self.guide, self._guide_n = False, None, 0
        self.placed = False
        self._collect: tuple[str, list] | None = None     # frames being averaged: map / select

        self.game: gm.Game | None = None
        self.selector: ds.DoorSelector | None = None
        self.t0: float | None = None
        self.t_stop: float | None = None
        self.run_count = 0
        self.canvas_ok = False
        self.marble = (False, (0.0, 0.0), (0.0, 0.0))
        self.marble_t = -1e9

        self.versus: versus.Attempt | None = None         # a person against the machine
        self.versus_pad = False
        self._pad_start = False
        self._world: DemoWorld | None = None
        self.sim = versus.load_sim()
        self.records: dict = {}

        self.windows = can_show_windows()                 # False on the Raspberry Pi
        self.job: jobs.Job | None = None
        self._reconnect: tuple[str | None, str | None] | None = None
        self.notes: list[dict] = []
        self._note_id = 0

        self._calls: queue.Queue = queue.Queue()
        self._seq = 0
        self._cond = threading.Condition()
        self.fast: dict = {}
        self.slow: dict = {}
        self.image: bytes = b""
        self.version = 0
        self._slow_t, self._slow_step = -1e9, None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)

    # ============================================================== from other threads
    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(5.0)

    def call(self, name: str, args: dict) -> object:
        f: Future = Future()
        self._calls.put((name, args, f))
        return f.result(timeout=15)

    def wait(self, version: int, timeout: float = 0.5) -> tuple[int, dict, dict, bytes]:
        with self._cond:
            self._cond.wait_for(lambda: self.version != version, timeout)
            return self.version, self.fast, self.slow, self.image

    # ============================================================== loop
    def _loop(self):
        try:
            while self._running:
                try:
                    self._iterate()
                except CommandError as e:
                    self.note(str(e), "error")
                except Exception as e:                     # never leave the platform tilted
                    self._end_game_now()
                    self.link.level()
                    self.note(f"{type(e).__name__}: {e}", "error")
                    time.sleep(0.2)
        finally:
            self._end_game_now()
            if self.job:
                self.job.stop()
            self.link.close()
            if self.camera:
                self.camera.close()

    def _iterate(self):
        frame = None
        simulated = self.versus is not None and self.versus.where == "sim"
        if simulated:                                       # the camera is not needed: faster loop
            time.sleep(0.015)
        elif self.camera:
            seq, frame = self.camera.wait(self._seq, 0.04)
            if seq == self._seq:
                frame = None
            self._seq = seq
        else:
            time.sleep(0.02)
        while True:
            try:
                name, args, f = self._calls.get_nowait()
            except queue.Empty:
                break
            try:
                f.set_result(getattr(self, "do_" + name)(**args))
            except Exception as e:
                f.set_exception(e)
        self._poll_link()
        self._poll_job()
        if self.link.pad_error:
            text, self.link.pad_error = self.link.pad_error, ""
            self.versus_pad = False
            if text != "Bluetooth did not start":
                text = "it needs the ESP32 with the new firmware"
            self.note(f"Gamepad not available: {text}", "error")
        t = time.monotonic()
        if self.camera and (self.camera.error or t - self.camera.t > CAMERA_SILENT_S):
            if self.playing:
                self._key(gm.KEY_ESC, t)
                self.note("No camera images: game stopped and platform levelled", "error")
            if self.versus and not simulated and self.versus.moving:
                self._versus_stop("No camera images")
            if self.camera.error:
                self._drop_camera(self.camera.error)
        if frame is not None and self.camera:
            self._process(frame, t)
        if self.versus:
            self._step_versus(t)
        if frame is not None or self.versus:
            self._publish(t)
        elif self.camera is None or t - self.camera.t > 0.2:
            self._publish(t)

    def _poll_link(self):
        try:
            self.link.poll()
        except Exception as e:                              # cable unplugged
            real = not self.link.demo
            self.link.close()
            if self.playing:
                self.game.goto(gm.END_GAME, time.monotonic(), "serial link lost")
                self._ended(time.monotonic())
            self._set_link(PlatformLink(self.cfg, None, demo=True))
            self.versus_pad = False
            if self.versus and self.versus.where == "real":
                self._versus_stop("The board was disconnected")
            if real:
                self.note(f"Arduino disconnected ({e})", "error")

    def _set_link(self, link):
        self.link = link
        if self.game:
            self.game.bridge = link

    # ============================================================== vision
    def _process(self, frame, t):
        frame = hg.apply_calibration(frame, self.cfg)
        if self.guide_on:
            last = self.guide.get("orientation") if self.guide else None
            due = self._guide_n % bg.ORIENTATION_EVERY == 0 or last is None or last["ok"] is not True
            res = bg.check_placement(frame, self.cfg, with_orientation=due)
            if not due and res["found"]:
                res["orientation"] = last
            self._guide_n += 1
            self.guide = res
            self.canvas_ok = res["found"]
            self._encode(cv2.resize(frame, GUIDE_SIZE, interpolation=cv2.INTER_AREA), 75)
            return
        try:
            canvas = hg.warp_board(frame, hg.compute_homography(frame, self.cfg), self.cfg)
        except RuntimeError:
            canvas = None
        self.canvas_ok = canvas is not None
        if canvas is not None and self._collect:
            self._collect_frame(canvas)
        if self.game:
            self._step_game(canvas, t)
        elif canvas is not None and self.maps:            # live marble outside of a game
            self.marble = bt.track_ball(canvas, bt.default_valid_mask(self.cfg), self.cfg, t)
        if self.marble[0]:
            self.marble_t = t
        self._encode(canvas if canvas is not None else cv2.resize(frame, GUIDE_SIZE), 82)

    def _encode(self, img, quality):
        self.image = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()

    def _collect_frame(self, canvas):
        what, frames = self._collect
        frames.append(canvas)
        if len(frames) < int(gm.game_cfg(self.cfg)["reference_frames"]):
            return
        self._collect = None
        board = ds.make_reference(frames)
        if what == "map":
            self._build_map(board)
        elif self.game and self.game.state == gm.SELECT:
            self.selector = ds.DoorSelector(board, self.cfg, n=2, doors=list(self.maps["doors"].values()))

    def _build_map(self, board):
        bt.reset_tracker()
        mask = bt.default_valid_mask(self.cfg)
        marble = any(bt.track_ball(board, mask, self.cfg, k / 30)[0] for k in range(2))
        bt.reset_tracker()
        if marble:
            self.map_error = "The marble is on the board: take it out and build the map again"
            raise CommandError(self.map_error)
        try:
            maps = gm.build_maps(board, self.cfg)
            gm.build_route(list(gm.game_cfg(self.cfg)["tour"]), maps)      # every door reachable
        except (ValueError, RuntimeError) as e:
            self.map_error = f"Map not valid: {e}"
            raise CommandError(self.map_error) from e
        self.maps, self.reference, self.map_error = maps, board, ""
        self.map_version += 1
        self.note("Map ready: all the doors are connected", "ok")

    def map_image(self) -> bytes | None:
        """Empty board; in red, where the centre of the marble cannot be."""
        maps, ref = self.maps, self.reference
        if maps is None or ref is None:
            return None
        blocked = np.logical_and(maps["grid"][gm.MAZE] != 0, maps["grid"][gm.BACK] != 0).astype(np.uint8)
        big = cv2.resize(blocked, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        img = ref.copy()
        img[big] = (0.45 * img[big] + 0.55 * np.array([38, 60, 214])).astype(np.uint8)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    # ============================================================== game
    @property
    def playing(self) -> bool:
        return self.game is not None and self.game.state in (gm.PLAYING, gm.RETURN)

    def _step_game(self, canvas, t, key=None):
        g = self.game
        before = g.state
        if g.state == gm.SELECT and self.selector and canvas is not None:
            if self.selector.update(canvas, t)["new"] is not None:
                self._picked(t)
        if self.demo:
            self._demo_marble()
        g.step(canvas, t, key)
        self.marble = g.ball
        if g.state in (gm.SELECT, gm.END_GAME) and canvas is not None:    # the game does not track here
            self.marble = bt.track_ball(canvas, g.valid_mask, self.cfg, t)
        if self.playing and before not in (gm.PLAYING, gm.RETURN):
            self.t0, self.t_stop = t, None
        if g.state == gm.END_GAME and before != gm.END_GAME:
            self._ended(t)

    def _ended(self, t):
        self.t_stop = t
        self.run_count += 1
        if self.game.log._f is not None:
            self.game.log._f.flush()

    def _key(self, key, t):
        """A key of main.py, without waiting for the next image."""
        self._step_game(None, t, key)

    def _new_selection(self):
        self.selector = None
        if not self.demo:                 # in the demo there are no hands, the doors are clicked
            self._collect = ("select", [])

    def _picked(self, t):
        if self.selector.done and not self.game.set_route(self.selector.chosen_labels, t):
            self._new_selection()

    def _demo_marble(self):
        """Demo: somebody puts the marble on the board when the game waits for it."""
        w = self.camera.cap.world
        if self.game.state == gm.WAIT_START and w.pos is None:
            w.place(*(self.maps["doors"]["a"] if self.game.mode == "tour" else (350, 52)))

    def _end_game_now(self):
        self._versus_off()
        if self.game:
            if self.playing:
                self._ended(time.monotonic())
            self.game.log.close()
            self.link.level()
        self.game = self.selector = self._collect = None

    def _need_idle(self, what: str):
        if self.playing or (self.versus and self.versus.moving):
            raise CommandError(f"Stop the game before {what}")
        if self.job and self.job.running:
            raise CommandError(f"Wait for the test to finish before {what}")

    # ============================================================== connections
    def _config(self) -> dict:
        c = options.apply(self.defaults, self.overrides)
        return demo_config(c) if self.demo else c

    def _drop_camera(self, why: str = ""):
        self._end_game_now()
        if self.camera:
            self.camera.close()
        self.camera, self.camera_status, self.camera_error = None, "error" if why else "off", why
        self.canvas_ok = self.guide_on = self.placed = False
        self.guide = self.maps = self.reference = None
        self.marble, self.image = (False, (0.0, 0.0), (0.0, 0.0)), b""
        hg.reset_homography()
        bt.reset_tracker()
        if why:
            self.note(f"Camera: {why}", "error")

    def do_camera(self, id=None):
        """id: number, "demo" or None (disconnect)."""
        self._need_idle("changing the camera")
        if self.camera_status == "opening":
            raise CommandError("The camera is still opening")
        self._drop_camera()
        self.demo = id == "demo"
        self.cfg = self._config()
        if id is None:
            return
        if self.demo:
            if not self.link.demo:                  # a simulated marble must never move the platform
                self.do_port(None)
                self.note("The demo uses the simulated Arduino", "info")
            self.camera = CameraThread(DemoCamera(self.cfg, self._demo_tilt), "demo")
            self.camera_status = "on"
            return
        self.camera_status = "opening"
        cam_id, cfg = int(id), self.cfg

        def work():                                 # opening can take seconds: not in the loop
            try:
                cap, err = open_camera(cfg, cam_id), ""
            except Exception as e:
                cap, err = None, str(e)
            try:
                self.call("camera_opened", dict(cap=cap, name=cam_id, error=err))
            except Exception:
                if cap is not None:
                    cap.release()
        threading.Thread(target=work, daemon=True).start()

    def do_camera_opened(self, cap, name, error):
        if cap is None:
            self.camera_status, self.camera_error = "error", error
            self.note(f"Camera: {error}", "error")
            return
        self.camera, self.camera_status = CameraThread(cap, str(name)), "on"

    def _demo_tilt(self):
        """Degrees that push the marble to the right and to the bottom of the image."""
        (p, r), b = self.link.units, self.link.bridge
        return r / b.units_per_deg_roll, p / b.units_per_deg_pitch

    def do_port(self, port=None):
        """port: name, or None for the simulated Arduino."""
        self._need_idle("changing the port")
        if self.demo and port:
            raise CommandError("The demo only uses the simulated Arduino: choose a real camera first")
        self._end_game_now()
        self.link.close()
        self._set_link(PlatformLink(self.cfg, None, demo=True))
        self.versus_pad = False
        if port:
            try:
                link = PlatformLink(self.cfg, port)
            except Exception as e:
                raise CommandError(f"{port} could not be opened. Is another program using it? ({e})") from e
            self.link.close()
            self._set_link(link)

    def do_refresh(self):
        self._ports_t = -1e9

    # ============================================================== setup
    def do_screen(self, name):
        if name not in SCREENS:
            raise CommandError("unknown screen")
        if name == self.screen:
            return
        if name in ("platform", "versus"):
            if self.playing:
                raise CommandError("Stop the game before moving the platform by hand")
            self._end_game_now()                    # its <0,0> frames would fight the manual commands
        if "platform" in (name, self.screen):
            self.link.level()
        if name == "versus":
            self.records = versus.real_records(self.log_dir, gm.game_cfg(self.cfg)["tour"])
        if self.screen == "versus":
            self._versus_off()
            self._versus_listen(False)
        if self.guide_on:
            self.guide_on = False
            hg.reset_homography()
        self.screen = name

    def do_guide(self, on=True):
        """Board placement guide. The platform has to be flat and still."""
        self._need_idle("placing the board")
        if on:
            if self.camera is None:
                raise CommandError("Connect the camera first")
            self._end_game_now()
            self.link.level(power=True)
            self.maps = self.reference = None
            self.placed = False
            if self.demo:
                self.camera.cap.moving = True
                self.camera.cap.world.pos = None
        hg.reset_homography()
        self.guide, self._guide_n, self.guide_on = None, 0, bool(on)

    def do_accept_board(self, force=False, skip=False):
        """force: accept it as it is. skip: it was already in place, without the guide."""
        if skip and not self.guide_on:
            if not self.canvas_ok:
                raise CommandError("The board is not seen by the camera")
            self.placed = True
            return
        if not self.guide_on or self.guide is None:
            raise CommandError("Start the board guide first")
        if not self.guide.get("ready") and not (force and self.guide.get("found")):
            raise CommandError("The board is not in place yet")
        hg.reset_homography()
        self.guide_on, self.placed = False, True

    def do_recheck(self):
        self._need_idle("checking the board again")
        hg.reset_homography()

    def do_map(self):
        self._need_idle("building the map")
        if self.camera is None:
            raise CommandError("Connect the camera first")
        if self.guide_on:
            raise CommandError("Finish placing the board first")
        if not self.canvas_ok:
            raise CommandError("The board is not seen by the camera")
        if not hg.orientation_confirmed():
            raise CommandError("The orientation is not confirmed yet: the 3 doors must be visible")
        self._end_game_now()
        self.link.level(power=True)
        if self.demo:
            self.camera.cap.world.pos = None
        self.map_error = ""
        self._collect = ("map", [])

    def do_check(self):
        """Pre-flight check: asks the Arduino for its status (nothing moves)."""
        if self.link.ready and not self.playing:
            self.link.submit("raw", ["?"])

    def checks(self) -> list[dict]:
        fps = self.camera.fps if self.camera else 0.0
        rtt, real = self.rtt(), not self.link.demo
        confirmed = self.canvas_ok and hg.orientation_confirmed()
        marble = time.monotonic() - self.marble_t < 1.0
        return [
            dict(key="camera", name="Camera", ok=self.camera is not None,
                 info="demo" if self.demo else f"id {self.camera.name}" if self.camera else "not connected"),
            dict(key="fps", name="Frame rate", ok=fps >= MIN_FPS, info=f"{fps:.0f} fps"),
            dict(key="arduino", name="Arduino", ok=self.link.ready and (real or self.demo),
                 info=self.link.name if real else "simulated"),
            dict(key="reply", name="Reply time", ok=rtt is not None and rtt < 25,
                 info=f"{rtt:.1f} ms" if rtt is not None else "not measured"),
            dict(key="orientation", name="Board and orientation", ok=confirmed,
                 info="doors found" if confirmed else "checking" if self.canvas_ok else "board not seen"),
            dict(key="map", name="Map", ok=self.maps is not None,
                 info="built" if self.maps else "not built"),
            dict(key="marble", name="Marble", ok=marble, info="seen" if marble else "not seen"),
        ]

    def rtt(self) -> float | None:
        r = list(self.link.port.rtt_ms)[-30:]
        return float(np.median(r)) if r else None

    # ============================================================== play
    def do_new_game(self, mode):
        self._need_idle("starting another game")
        if self.screen in ("platform", "versus"):
            raise CommandError("Open the Play screen first")
        if self.maps is None or self.guide_on:
            raise CommandError("Build the map in Setup first")
        if not self.link.ready:
            raise CommandError("The Arduino is still starting")
        if mode not in ("select", "tour"):
            raise CommandError("unknown mode")
        self._end_game_now()
        prefix = f"{'demo' if self.demo else 'run'}_{time.strftime('%Y%m%d_%H%M%S')}"
        path, n = self.log_dir / f"{prefix}_{mode}.csv", 1
        while path.exists():                        # two games in the same second
            n += 1
            path = self.log_dir / f"{prefix}_{n}_{mode}.csv"
        cfg = copy.deepcopy(self.cfg)
        log, c = gm.RunLog(path, echo=False), cfg["control"]
        log.event(0.0, gm.INIT, f"GUI, mode {mode}, Arduino {self.link.name}, control {c['mode']}, "
                                f"max tilt {c['max_tilt_deg']} deg")
        if not self.demo:
            ok, png = cv2.imencode(".png", self.reference)
            if ok:
                path.with_name(path.stem + "_board.png").write_bytes(png.tobytes())
        self.game = gm.Game(cfg, mode, self.link, dict(self.maps, clearance_px=gm.clearance(cfg)), log)
        self.link.level(power=True)
        self.t0 = self.t_stop = None
        if mode == "tour":
            if not self.game.set_route(list(self.game.gc["tour"]), time.monotonic()):
                message = self.game.message
                self._end_game_now()
                raise CommandError(message)
        else:
            self._new_selection()

    def do_pick(self, door):
        """Door chosen with the mouse instead of the finger."""
        g = self.game
        if not g or g.state != gm.SELECT:
            raise CommandError("Start Select mode first")
        if door not in ds.DOOR_LABELS:
            raise CommandError("unknown door")
        if self.selector is None:
            self._collect = None
            self.selector = ds.DoorSelector(self.reference, self.cfg, n=2,
                                            doors=list(self.maps["doors"].values()))
        i = ds.DOOR_LABELS.index(door)
        if self.selector.chosen and self.selector.chosen[-1] == i:
            self.selector.chosen.pop()                   # a second click takes it back
            return
        self.selector.chosen.append(i)
        self._picked(time.monotonic())

    def do_key(self, key):
        g, t = self.game, time.monotonic()
        if not g:
            raise CommandError("No game running")
        if key == "start":
            if g.state != gm.WAIT_START:
                raise CommandError("The game is not waiting to start")
            self._key(gm.KEY_SPACE, t)
            if not self.playing:
                raise CommandError(g.message[:1].upper() + g.message[1:])
        elif key == "again":
            if g.state != gm.END_GAME:
                raise CommandError("The game has not finished")
            self.do_new_game(g.mode)                     # a new log file for each game
        elif key == "next":
            if not self.playing:
                raise CommandError("No leg is running")
            self._key(ord("n"), t)
        elif key == "abort":
            self._key(gm.KEY_ESC, t)
        else:
            raise CommandError("unknown key")

    def do_leave_game(self):
        if self.playing:
            self._key(gm.KEY_ESC, time.monotonic())
        self._end_game_now()

    def do_demo_marble(self, x, y):
        if not self.demo:
            raise CommandError("Only in demo mode")
        self.camera.cap.world.place(float(x), float(y))

    def do_stop(self):
        """Always available: ends whatever is moving the platform and leaves it flat."""
        self._stop_all()
        self.note("Stopped: platform flat", "info")

    def do_alone(self):
        """Network mode: no page is connected, so nobody could press STOP."""
        self._stop_all()
        self.note("No browser connected: stopped and platform flat", "error")

    def _stop_all(self):
        if self.job and self.job.running and self.job.name != "unit":
            self.job.stop()
        if self.playing:
            self._key(gm.KEY_ESC, time.monotonic())
        if self.versus:
            self._versus_stop("Stopped")
        self.link.level()

    # ============================================================== versus: a person against the machine
    def do_versus(self, where, labels):
        """New attempt, it waits for Start. where: "sim" or "real"."""
        self._need_idle("starting another one")
        if self.screen != "versus":
            raise CommandError("Open the Versus screen first")
        tour = list(gm.game_cfg(self.cfg)["tour"])
        labels = [str(x) for x in labels]
        if labels != tour and not (len(labels) == 2 and labels[0] != labels[1] and set(labels) <= set(ds.DOOR_LABELS)):
            raise CommandError("Choose an entrance and a different exit")
        key, world = versus.challenge_key(labels), None
        if where == "sim":
            maps = self.sim
            if self._world is None:
                self._world = DemoWorld(demo_config(self.defaults), cv2.imdecode(np.fromfile(PHOTO, np.uint8), 1))
            world = self._world
        elif where == "real":
            maps = self.maps
            if maps is None or self.guide_on:
                raise CommandError("Build the map in Setup first")
            if not self.link.ready:
                raise CommandError("The board is still starting")
            if self.link.demo and not self.demo:
                raise CommandError("Choose the port of the platform first")
        else:
            raise CommandError("unknown place")
        self._versus_off()
        record = self._versus_records(where).get(key)
        self.versus = versus.Attempt(labels, where, maps, self.cfg, record, world)
        if world is None:
            self.link.level(power=True)
            bt.reset_tracker()
            if self.demo:                                 # nobody else can put it there
                self.camera.cap.world.place(*maps["doors"][labels[0]])
        else:
            self.image = b""

    def _versus_records(self, where) -> dict:
        """The marble of the demo is the simulated one: its records are the ones of the simulation."""
        return self.sim["records"] if where == "sim" or self.demo else self.records

    def do_versus_start(self):
        if not self.versus:
            raise CommandError("Choose a challenge first")
        if why := self.versus.start(time.monotonic()):
            raise CommandError(why)

    def do_versus_input(self, x, y, n):
        """Arrow keys: -1, 0 or 1, right and down of the board positive."""
        if self.versus:
            self.versus.set_keys(float(np.clip(float(x), -1, 1)), float(np.clip(float(y), -1, 1)), float(n),
                                 time.monotonic())

    def do_versus_leave(self):
        self._versus_off()

    def do_versus_pad(self, on):
        """Gamepad instead of the keyboard. It is connected to the ESP32, also for the simulation."""
        if on:
            self._need_idle("changing the control")
            if self.screen != "versus":
                raise CommandError("Open the Versus screen first")
            if self.link.demo and not self.demo:
                raise CommandError("The gamepad is connected to the ESP32: choose its port first")
            if not self.link.ready:
                raise CommandError("The board is still starting")
        self._versus_listen(bool(on))

    def _versus_listen(self, on):
        if on != self.versus_pad:
            self.versus_pad = on
            self.link.listen(on)

    def _versus_stop(self, why):
        self.versus.stop(why, time.monotonic())
        if self.versus.where == "real":
            self.link.level()

    def _versus_off(self):
        if self.versus:
            self._versus_stop("Stopped")
        self.versus = None

    def _step_versus(self, t):
        v = self.versus
        if self.versus_pad:
            start = v.set_stick(self.link.pad)
            if start and not self._pad_start and v.state == versus.WAIT:
                v.start(t)
            self._pad_start = start
        else:
            v.stick = None
        moving = v.moving
        found, pos, _ = self.marble
        v.step(t, pos if found and self.canvas_ok else None)
        if v.where == "real":
            if v.state == versus.RUN:
                self.link.send_tilt(*v.command)
            elif moving and not v.moving:
                self.link.level()

    def _versus_state(self, t):
        v = self.versus
        if not v:
            return None
        out = v.view(t)
        if v.where == "sim":                                  # the digital twin, with its own delay
            b, (x, y) = self.link.bridge, v.world.tilt
            out["servos"] = [round(a, 1) for a in firmware_model.tilt_pose(y * b.units_per_deg_pitch,
                                                                         x * b.units_per_deg_roll)]
        return out

    # ============================================================== manual control
    def do_move(self, kind, args):
        if self.screen != "platform":
            raise CommandError("The platform is only moved by hand from the Platform screen")
        if self.job and self.job.running and self.job.name != "unit":
            raise CommandError("A test is running")
        if not self.link.ready:
            raise CommandError("The Arduino is still starting")
        if self.link.pad_on or self.link.pad_starting:
            if kind != "raw" or str(args[0]).strip() != "?":
                raise CommandError("The gamepad has the control: disconnect it first")
        if kind == "raw" and str(args[0]).strip().startswith("<"):
            raise CommandError("Frames <p,r> are only for the game: use I<pitch>,<roll>")
        self.link.submit(kind, args)

    def do_gamepad(self, on=True):
        """PS3 gamepad connected by Bluetooth to the ESP32 (firmware/include/gamepad.h)."""
        if not on:
            if self.link.pad_on or self.link.pad_starting:
                self.link.gamepad(False)
            return
        if self.screen != "platform":
            raise CommandError("The gamepad is used from the Platform screen")
        if self.job and self.job.running and self.job.name != "unit":
            raise CommandError("A test is running")
        if not self.link.ready:
            raise CommandError("The board is still starting")
        self.link.gamepad(True)

    # ============================================================== lab
    def do_option(self, key, value):
        if self.playing or (self.versus and self.versus.moving):
            raise CommandError("Stop the game before changing the settings")
        self.overrides[key] = options.check(key, value)
        if options.get(self.defaults, key) == self.overrides[key]:
            del self.overrides[key]
        self._options_changed()

    def do_reset_options(self):
        if self.playing or (self.versus and self.versus.moving):
            raise CommandError("Stop the game before changing the settings")
        self.overrides = {}
        self._options_changed()

    def _options_changed(self):
        options.save_overrides(self.overrides, self.overrides_path)
        self.cfg = self._config()
        if self.game:
            self.game.cfg = self.cfg
            self.game.maps["clearance_px"] = gm.clearance(self.cfg)
        s, b = self.cfg["serial"], self.link.bridge
        b.units_per_deg_pitch = float(s["units_per_deg_pitch"])
        b.units_per_deg_roll = float(s["units_per_deg_roll"])

    def do_job(self, name):
        """The programs that use the camera or the port need them free: they are given back later."""
        if name not in jobs.COMMANDS:
            raise CommandError("unknown test")
        if name in jobs.WINDOWED and not self.windows:
            raise CommandError(NO_WINDOWS)
        self._need_idle("running a test")
        if name == "unit":
            self._reconnect = None
            self.job = jobs.Job(name)
            return
        port = None if self.link.demo else self.link.name
        if name == "serial" and not port:
            raise CommandError("Connect the Arduino first")
        self._end_game_now()
        camera = self.camera.name if self.camera and name != "serial" else None
        if camera is not None:
            self._drop_camera()
        if name == "serial":
            self.link.close()                        # it sends <0,0> first
            self._set_link(PlatformLink(self.cfg, None, demo=True))
        self._reconnect = (camera, port if name == "serial" else None)
        self.job = jobs.Job(name, port)

    def do_stop_job(self):
        if self.job:
            self.job.stop()

    def _poll_job(self):
        if not self.job or self.job.running or self._reconnect is None:
            return
        (camera, port), self._reconnect = self._reconnect, None
        self.defaults = load_config()                  # the tools can change settings.yaml
        self.cfg = self._config()
        if port:
            self.do_port(port)
        if camera is not None:
            self.do_camera(camera)

    # ============================================================== state for the page
    def note(self, text: str, kind: str = "info"):
        self._note_id += 1
        self.notes = (self.notes + [dict(id=self._note_id, text=text, kind=kind)])[-8:]

    def _publish(self, t):
        g, link = self.game, self.link
        found, pos, vel = self.marble
        seen = bt.apparent_px(pos, self.cfg) if found else None
        servos, right_front = link.servos(), self._demo_tilt()
        leg = g.leg if self.playing else None
        fast = dict(
            t=round(t, 3), fps=round(self.camera.fps, 1) if self.camera else 0,
            hz=round(g.fps, 1) if g else 0,
            view="camera" if self.guide_on or not self.canvas_ok else "board",
            state=g.state if g else "IDLE", message=g.message if g else "",
            elapsed=round((self.t_stop or t) - self.t0, 2) if g and self.t0 is not None else None,
            leg_s=round(t - leg.t_start, 2) if leg and leg.t_start is not None else None,
            ball=[round(float(v), 1) for v in pos] if found else None,
            seen=[round(float(v), 1) for v in seen] if seen else None,
            speed=round(float(np.hypot(*vel)), 1) if found else None,
            target=[round(float(v), 1) for v in g.target] if leg and g.target is not None else None,
            tilt=[round(v, 2) for v in right_front],       # + right side down, + door d side down
            servos=[round(a, 1) for a in servos] if servos else None, servos_known=link.model.known,
            rtt=round(link.port.rtt_ms[-1], 2) if link.port.rtt_ms else None,
            pad=self._pad_state(), versus=self._versus_state(t),
            select=self._select_state() if g and g.state == gm.SELECT else None,
            guide=self._guide_state() if self.guide_on else None,
        )
        step = (fast["state"], g.leg_i if g else 0, id(g))     # the route always goes with its state
        if t - self._slow_t > 0.2 or step != self._slow_step:
            self._slow_t, self._slow_step = t, step
            self.slow = self._slow_state(t)
        with self._cond:
            self.fast = fast
            self.version += 1
            self._cond.notify_all()

    def _versus_lists(self):
        if self.screen != "versus":
            return None
        return dict(real={k: r["total"] for k, r in self._versus_records("real").items()},
                    sim={k: r["total"] for k, r in self.sim["records"].items()}, doors=self.sim["doors"])

    def _pad_state(self):
        link = self.link
        if not link.pad_on and not link.pad_starting and not self.versus_pad:
            return None
        p = link.pad or {}
        return dict(link=p.get("link", False), level=p.get("level", 1), buttons=p.get("buttons", []),
                    left=p.get("left", [0, 0]), right=p.get("right", [0, 0]), l2=p.get("l2", 0), r2=p.get("r2", 0),
                    released=link.pad is not None and p.get("servos") is None)

    def _select_state(self):
        sel = self.selector
        st = sel.state if sel else {}
        tip, cand = st.get("tip"), st.get("candidate")
        return dict(chosen=sel.chosen_labels if sel else [], ready=sel is not None or self.demo,
                    tip=[float(v) for v in tip] if tip is not None else None,
                    candidate=ds.DOOR_LABELS[cand] if cand is not None else None,
                    progress=round(float(st.get("progress", 0.0)), 2), message=st.get("message", ""))

    def _guide_state(self):
        r = self.guide
        if r is None:
            return None
        k = GUIDE_SIZE[0] / float(self.cfg["camera"]["width"])

        def pts(p):
            return [[round(float(x) * k, 1), round(float(y) * k, 1)] for x, y in np.reshape(p, (-1, 2))]
        o, found = r.get("orientation"), r["found"]
        return dict(found=found, ready=bool(r["ready"]), aligned=bool(r["aligned"]), hints=list(r["hints"]),
                    red=pts(r["target"]["red"]), board=pts(r["target"]["board"]),
                    entrances=pts(r["target"]["entrances"])[0], exit=pts(r["target"]["exit"])[0],
                    corners=pts(r["corners"]) if found else None,
                    error=round(r["max_error_px"]) if found else None,
                    scale=round(100 * r["scale"]) if found else None,
                    orientation=None if o is None or o["ok"] is None else bool(o["ok"]))

    def _slow_state(self, t):
        if t - self._ports_t > 3.0:
            self._ports_t = t
            try:
                self.ports = list_ports()
            except Exception:
                self.ports = []
        g, link = self.game, self.link
        game = None
        if g:
            legs = [dict(start=lg.start, goal=lg.goal, kind=lg.kind,
                         path=[[int(x), int(y)] for x, y in lg.path],
                         s=round(lg.t_end - lg.t_start, 1) if lg.t_end is not None else None) for lg in g.legs]
            game = dict(mode=g.mode, legs=legs, leg=g.leg_i, log=g.log.path.name,
                        complete=bool(legs) and g.leg_i >= len(legs),
                        events=[dict(t=round(e[0] - self.t0, 1) if self.t0 else None, text=e[1])
                                for e in g.log.events[-14:]])
        return dict(
            screen=self.screen, demo=self.demo, windows=self.windows,
            camera=dict(status=self.camera_status, name=self.camera.name if self.camera else None,
                        error=self.camera_error, default=self.defaults["camera"].get("id", 0)),
            link=dict(real=not link.demo, name=link.name, ready=link.ready, released=link.servos() is None,
                      rtt=self.rtt(), lost=link.bridge.timeouts, lines=list(link.lines)[-60:],
                      busy=not link.idle, default=self.defaults["serial"].get("port")),
            ports=self.ports, checks=self.checks(),
            doors={k: [int(v[0]), int(v[1])] for k, v in self.maps["doors"].items()} if self.maps else None,
            map=dict(version=self.map_version if self.maps else 0, error=self.map_error,
                     busy=bool(self._collect and self._collect[0] == "map")),
            placed=self.placed, board_seen=self.canvas_ok,
            oriented=self.canvas_ok and not self.guide_on and hg.orientation_confirmed(),
            game=game, tour=gm.game_cfg(self.cfg)["tour"], versus=self._versus_lists(),
            options=options.describe(self.defaults, options.apply(self.defaults, self.overrides)),
            changed=len(self.overrides),
            job=self.job.state() if self.job else None, runs=self.run_count, notes=self.notes)
