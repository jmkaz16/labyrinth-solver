"""Servo angles that the firmware applies for each command (firmware/src/stewart.cpp).

The servos have no position feedback, so the 3D view shows the pose COMMANDED to the platform,
computed here with the same mixing as the Arduino. The demo mode uses it as a fake Arduino too.
"""
from __future__ import annotations

import random
import re

MAX_TILT = 40           # firmware/include/config.h
SEQ_DELAY_S = 0.2

POSES = {
    "H": (90, 90, 90, 90, 90, 90),
    "U": (180, 0, 180, 0, 180, 0), "D": (0, 180, 0, 180, 0, 180),
    "L": (135, 90, 45, 45, 90, 135), "R": (45, 90, 135, 135, 90, 45),
    "B": (135, 135, 135, 45, 45, 45), "F": (45, 45, 45, 135, 135, 135),
    "b": (135, 135, 45, 135, 45, 45), "f": (45, 45, 145, 45, 135, 135),
    "l": (45, 135, 45, 45, 135, 45), "r": (135, 45, 135, 135, 45, 135),
    "a": (45,) * 6, "d": (135,) * 6,
    "1": (45, 45, 135, 135, 135, 45), "2": (135, 45, 45, 45, 135, 135),
    "3": (135, 135, 45, 45, 45, 135), "4": (45, 135, 135, 135, 45, 45),
}
SEQUENCES = {"s": "ad", "S": "FLBR", "T": "HFHLHBHR", "o": "12341", "O": "flbr"}
NUMBERS = re.compile(r"^(?:<(-?\d+),(-?\d+)>|([IMPJ])(-?\d+),(-?\d+))$")


def _around_90(*deltas) -> tuple[float, ...]:
    return tuple(90 + max(-MAX_TILT, min(MAX_TILT, d)) for d in deltas)


def _scale(v: int) -> float:
    return max(-90, min(90, v)) * MAX_TILT / 90


def tilt_pose(pitch: int, roll: int) -> tuple[float, ...]:
    p, r = _scale(pitch), _scale(roll)
    return _around_90(p + r, p - r, -p + r, p + r, -p - r, -p + r)


def shift_pose(pitch: int, roll: int) -> tuple[float, ...]:
    p, r = -_scale(pitch), _scale(roll)
    return _around_90(-p - r, -p, -p + r, p + r, p, p - r)


def platform_pose(x: int, y: int) -> tuple[float, ...]:
    hi, lo = (lambda v: 120 <= v <= 180), (lambda v: 0 <= v <= 60)
    for letter, hit in (("1", hi(x) and hi(y)), ("2", hi(x) and lo(y)), ("3", lo(x) and lo(y)),
                        ("4", lo(x) and hi(y)), ("B", 0 <= x < 60), ("F", 120 < x <= 180),
                        ("L", 0 <= y < 60), ("R", 120 < y <= 180)):
        if hit:
            return tuple(POSES[letter])
    return tuple(POSES["H"])


class ServoModel:
    """Follows the commands sent. `angles` is None while the servos are released."""

    def __init__(self):
        self.angles: tuple[float, ...] | None = None
        self.units = (0, 0)                 # last (pitch, roll) tilt, firmware units
        self.known = True                   # False after the random moves
        self._steps: list[tuple[float, tuple | None]] = []

    def apply(self, line: str, t: float) -> bool:
        """Returns False if the firmware would answer with an error."""
        line = line.strip()
        self._steps, self.known = [], True
        if line == "?":
            return True
        if line == "X":
            self.angles, self.units = None, (0, 0)
            return True
        if line in POSES:
            self.angles = tuple(float(a) for a in POSES[line])
            self.units = {"f": (-90, 0), "b": (90, 0), "l": (0, -90), "r": (0, 90)}.get(line, (0, 0))
            return True
        if line in SEQUENCES:
            self.units = (0, 0)
            self._steps = [(t + i * SEQ_DELAY_S, POSES[c]) for i, c in enumerate(SEQUENCES[line])]
            return True
        if line in ("m", "z"):              # random angles drawn by the Arduino: not known here
            self.units, self.known = (0, 0), False
            n, dt = (4, 0.5) if line == "m" else (18, 0.1)
            self._steps = [(t + i * dt, tuple(random.uniform(30, 150) for _ in range(6))) for i in range(n)]
            if line == "m":
                self._steps.append((t + n * dt, POSES["H"]))
            return True
        m = NUMBERS.match(line)
        if not m:
            return False
        kind = m[3] or "I"
        a, b = int(m[1] or m[4]), int(m[2] or m[5])
        if kind == "I":
            self.angles, self.units = tilt_pose(a, b), (max(-90, min(90, a)), max(-90, min(90, b)))
        elif kind == "M":
            self.angles, self.units = shift_pose(a, b), (0, 0)
        elif kind == "P":
            self.angles, self.units = platform_pose(a, b), (0, 0)
        else:
            if not 1 <= a <= 6:
                return False
            now = list(self.angles or POSES["H"])
            now[a - 1] = float(max(0, min(180, b)))
            self.angles = tuple(now)
        return True

    def at(self, t: float) -> tuple[float, ...] | None:
        while self._steps and self._steps[0][0] <= t:
            self.angles = tuple(float(a) for a in self._steps.pop(0)[1])
        return self.angles

    def duration(self, t: float) -> float:
        return max(0.0, self._steps[-1][0] - t) if self._steps else 0.0
