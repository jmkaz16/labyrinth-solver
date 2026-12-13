"""Demo mode: a simulated camera, board and marble, to show the GUI without any hardware.

The camera images are drawn (a photo of the real empty board seen through a fake camera, with the
marble on it), and from there on everything is the real code: homography, tracker, A*, control.
The marble follows what was measured on the platform: 330 px/s2 per degree, 0.17 s of delay,
static friction and a slightly uneven floor.
"""
from __future__ import annotations

import copy
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from vision import board_guide as bg
from vision import map_builder as mb

PHOTO = Path(__file__).with_name("demo_board.jpg")
ACCEL, DELAY_S, STICTION_DEG, SERVO_LAG_S = 330.0, 0.13, 1.1, 0.04
PLACING_S = 7.0                        # the board slides to its place in this time


def demo_config(config: dict) -> dict:
    """Same settings, without lens distortion or parallax (the fake camera has none)."""
    c = copy.deepcopy(config)
    c["camera"]["camera_matrix"], c["camera"]["dist_coeffs"] = [], []
    c.setdefault("tracker", {})["parallax_correction"] = False
    return c


def draw_board(photo: np.ndarray, pos, config: dict) -> np.ndarray:
    """Rectified image of the board with the marble on it (pos None: empty)."""
    img = photo.copy()
    if pos is not None:
        p = tuple(int(round(v * 16)) for v in pos)
        r = int(config["board"]["ball_radius_px"])
        cv2.circle(img, (p[0] + 80, p[1] + 80), r * 16, (175, 180, 182), -1, cv2.LINE_AA, 4)
        cv2.circle(img, p, r * 16, (122, 205, 62), -1, cv2.LINE_AA, 4)
        cv2.circle(img, (p[0] - 112, p[1] - 112), 4 * 16, (205, 245, 190), -1, cv2.LINE_AA, 4)
    return img


class DemoWorld:
    """The marble on the board. Canvas pixels and seconds."""

    def __init__(self, config: dict, photo: np.ndarray, seed: int = 3):
        s = mb._segment(photo, config, 0, board_region=False, require_white=True)
        free = s["free"].astype(np.uint8)
        free[:, :28] = free[:30] = free[634:] = 0           # outside of the outer wall
        free[:, 605:] = free[570:, 392:] = free[:80, 570:] = 0
        dist = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        self.dist = cv2.GaussianBlur(dist, (0, 0), 1.5)
        self.gy, self.gx = np.gradient(self.dist)
        r = np.random.default_rng(seed)
        self.rng = r
        smooth = [cv2.GaussianBlur(r.normal(size=photo.shape[:2]).astype(np.float32), (0, 0), 25) for _ in range(2)]
        self.bump = [0.3 * b / b.std() for b in smooth]
        self.radius = float(config["board"]["ball_radius_px"]) - 3.0
        self.reset()

    def reset(self) -> None:
        """No marble, flat and still."""
        self.pos: np.ndarray | None = None
        self.vel = np.zeros(2)
        self.tilt = np.zeros(2)
        self.queue: deque = deque()
        self.t = 0.0

    def place(self, x: float, y: float) -> None:
        self.pos, self.vel = np.array([x, y], dtype=float), np.zeros(2)
        for _ in range(60):
            self._push_out()

    def _at(self, m) -> float:
        x, y = int(np.clip(self.pos[0], 0, 639)), int(np.clip(self.pos[1], 0, 660))
        return float(m[y, x])

    def _normal(self) -> np.ndarray:
        n = np.array([self._at(self.gx), self._at(self.gy)])
        k = np.hypot(*n)
        return n / k if k > 1e-6 else n

    def _push_out(self) -> None:
        d = self._at(self.dist)
        if d < self.radius:
            n = self._normal()
            self.pos += n * min(3.0, self.radius - d)
            vn = float(self.vel @ n)
            if vn < 0:
                self.vel -= 1.25 * vn * n

    def step(self, dt: float, tilt_xy) -> None:
        """tilt_xy: degrees that push the marble towards +x and +y of the canvas."""
        h = 0.004
        for _ in range(max(1, int(round(dt / h)))):
            self.t += h
            self.queue.append((self.t, np.asarray(tilt_xy, dtype=float)))
            while len(self.queue) > 1 and self.queue[1][0] <= self.t - DELAY_S:
                self.queue.popleft()
            self.tilt += (self.queue[0][1] - self.tilt) * h / (SERVO_LAG_S + h)
            if self.pos is None:
                continue
            a = self.tilt + [self._at(self.bump[0]), self._at(self.bump[1])]
            if self._at(self.dist) < self.radius + 0.5:
                n = self._normal()
                if a @ n < 0:
                    a = a - (a @ n) * n
            speed = np.hypot(*self.vel)
            if speed < 4 and np.hypot(*a) < STICTION_DEG:
                self.vel[:] = 0
                continue
            self.vel += ACCEL * a * h
            speed = np.hypot(*self.vel)
            self.vel *= max(0.0, 1 - 40 * h / max(speed, 1e-6))
            self.pos += self.vel * h
            self._push_out()


class DemoCamera:
    """Looks like a cv2.VideoCapture at 30 fps."""

    def __init__(self, config: dict, tilt_fn):
        self.cfg, self.tilt_fn = config, tilt_fn
        self.photo = cv2.imdecode(np.fromfile(PHOTO, np.uint8), cv2.IMREAD_COLOR)
        self.world = DemoWorld(config, self.photo)
        self.placing = 1.0                           # 1 = badly placed, 0 = in place
        self.moving = False
        rng = np.random.default_rng(1)
        table = cv2.GaussianBlur(rng.normal(0, 1, (720, 1280)).astype(np.float32), (0, 0), 1, sigmaY=40)
        self.table = np.clip(np.array([120, 160, 190]) + 60 * table[..., None] / max(1e-6, table.std()) * 0.12,
                             0, 255).astype(np.uint8)
        self._next = self._last = time.monotonic()

    def isOpened(self) -> bool:
        return True

    def release(self) -> None:
        pass

    def _quad(self) -> np.ndarray:
        red = bg.target_layout(self.cfg, (1280, 720))["red"].astype(np.float64)
        k, c = self.placing, red.mean(axis=0)
        a = np.radians(9 * k)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return ((red - c) @ turn.T * (1 - 0.06 * k) + c + np.array([95, -38]) * k).astype(np.float32)

    def board(self) -> np.ndarray:
        return draw_board(self.photo, self.world.pos, self.cfg)

    def read(self):
        wait = self._next - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        now = time.monotonic()
        self._next = max(self._next + 1 / 30, now)
        dt, self._last = min(0.2, now - self._last), now
        if self.moving and self.placing > 0:
            self.placing = max(0.0, self.placing - dt / PLACING_S)
        self.world.step(dt, self.tilt_fn())
        H = cv2.getPerspectiveTransform(np.float32(self.cfg["board"]["red_corner_dst_px"]), self._quad())
        frame = cv2.warpPerspective(self.board(), H, (1280, 720), dst=self.table.copy(),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        return True, frame
