"""One serial link shared by the game and the manual control.

Only one program (and one part of it) can use the port, and opening it resets the Arduino, so the
GUI opens it once. The game sends <pitch,roll> frames through SerialBridge; the manual control
sends any firmware command, one at a time, waiting for its "K" without blocking the loop.
"""
from __future__ import annotations

import threading
import time
from collections import deque

import serial
import serial.tools.list_ports

from comms.serial_bridge import SerialBridge
from ui.firmware_model import ServoModel

BOOT_S = 2.5                    # the UNO resets when the port is opened
REPLY_TIMEOUT_S = 6.0           # the longest firmware sequences take ~2.5 s
LATEST = ("tilt", "move", "plat", "servo")      # sliders: only the last value matters


def list_ports() -> list[dict]:
    out = []
    for p in serial.tools.list_ports.comports():
        text = f"{p.description} {p.manufacturer or ''}".lower()
        out.append({"port": p.device, "name": p.description,
                    "arduino": any(k in text for k in ("arduino", "ch340", "usb serial", "usb-serial", "wch"))})
    return sorted(out, key=lambda p: not p["arduino"])


def command_for(kind: str, args) -> str:
    """GUI action -> firmware command."""
    def clamp(v, lo, hi):
        return int(max(lo, min(hi, round(float(v)))))
    if kind == "raw":
        text = str(args[0]).strip()
        if not text or len(text) > 40 or not text.isascii() or not text.isprintable():
            raise ValueError("bad command")
        return text
    a, b = args
    if kind == "tilt":
        return f"I{clamp(a, -90, 90)},{clamp(b, -90, 90)}"
    if kind == "move":
        return f"M{clamp(a, -90, 90)},{clamp(b, -90, 90)}"
    if kind == "plat":
        return f"P{clamp(a, 0, 180)},{clamp(b, 0, 180)}"
    if kind == "servo":
        return f"J{clamp(a, 1, 6)},{clamp(b, 0, 180)}"
    raise ValueError(f"unknown action {kind!r}")


class TimedPort:
    """serial.Serial with a reader thread, to time every reply exactly (the loop only polls the
    port once per camera frame, too coarse to measure a few ms)."""

    def __init__(self, port):
        self.port = port
        self.rtt_ms: deque[float] = deque(maxlen=120)
        self.error: str | None = None
        self._rx, self._lock, self._sent = bytearray(), threading.Lock(), None
        self._run = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._run:
            try:
                data = self.port.read(max(1, self.port.in_waiting))
            except Exception as e:                       # cable unplugged
                if self._run:
                    self.error = str(e) or type(e).__name__
                return
            if not data:
                continue
            with self._lock:
                self._rx += data
                if self._sent is not None and b"K" in data:
                    self.rtt_ms.append(1e3 * (time.perf_counter() - self._sent))
                    self._sent = None

    @property
    def in_waiting(self) -> int:
        return len(self._rx)

    @property
    def is_open(self) -> bool:
        return self.port.is_open

    def read(self, n: int) -> bytes:
        with self._lock:
            out = bytes(self._rx[:n])
            del self._rx[:n]
        return out

    def write(self, data: bytes) -> int:
        if self.error:
            raise serial.SerialException(self.error)
        self._sent = time.perf_counter()
        return self.port.write(data)

    def flush(self) -> None:
        self.port.flush()

    def close(self) -> None:
        self._run = False
        self._thread.join(0.3)
        self.port.close()


class DemoPort:
    """Fake Arduino: answers like the firmware, about as fast as the real one (7 ms)."""

    def __init__(self):
        self.is_open = True
        self.model = ServoModel()
        self._out: deque[tuple[float, bytes]] = deque()
        self._lock = threading.Lock()
        self._say(0.3, "# Stewart ready (PCA9685). Demo, no Arduino.")

    def _say(self, delay: float, *lines: str) -> None:
        with self._lock:
            self._out.append((time.monotonic() + delay, "".join(x + "\r\n" for x in lines).encode()))

    @property
    def in_waiting(self) -> int:
        return 0

    def read(self, n: int) -> bytes:
        time.sleep(0.001)
        with self._lock:
            if self._out and self._out[0][0] <= time.monotonic():
                return self._out.popleft()[1]
        return b""

    def write(self, data: bytes) -> int:
        line = data.decode("ascii").strip()
        t = time.monotonic()
        if line == "?":
            a = self.model.at(t) or (90,) * 6
            self._say(0.012, f"# state={'STREAMING' if self.model.angles else 'IDLE'}",
                      "# servos=" + "/".join(str(round(x)) for x in a), "K")
        elif self.model.apply(line, t):
            self._say(0.0065 + self.model.duration(t), "K")
        else:
            self._say(0.005, "E,unknown command (send ? for help)")
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


class PlatformLink:
    """Bridge of the game (poll_rx, send_tilt, close) + queue of manual commands."""

    def __init__(self, config: dict, port: str | None, demo: bool = False):
        s = config["serial"]
        self.demo, self.name = demo, "demo" if demo else port
        raw = DemoPort() if demo else serial.Serial(port, int(s["baud_rate"]), timeout=0.02,
                                                    write_timeout=0.2, rtscts=False)
        self.device = raw
        self.port = TimedPort(raw)
        self.bridge = SerialBridge(self.port, int(s["baud_rate"]), float(s["timeout_comm"]),
                                   units_per_deg=float(s["units_per_deg"]),
                                   units_per_deg_pitch=s.get("units_per_deg_pitch"),
                                   units_per_deg_roll=s.get("units_per_deg_roll"))
        self.model = ServoModel()
        self.opened = time.monotonic()
        self.ready = False
        self.moved = False                  # nothing has been sent that powers the servos
        self.lines: deque[str] = deque(maxlen=200)      # console of the Platform screen
        self._jobs: deque[tuple[str, list]] = deque()
        self._latest: dict[str, list] = {}
        self._waiting: tuple[str, float] | None = None
        self._rx: list[str] = []
        self.replies = 0                    # manual commands answered
        self._flat = False                  # <0,0> waiting to be sent

    # ------------------------------------------------------------------ both
    def poll(self) -> None:
        """Once per loop: reads the replies and sends the next manual command."""
        if self.port.error:
            raise serial.SerialException(self.port.error)
        now = time.monotonic()
        for line in self.bridge.poll_rx():
            if line.startswith("# Stewart ready"):
                self.ready = True
            if self._waiting:
                if line == "K":
                    self.lines.append("K")
                    self._waiting = None
                    self.replies += 1
                    continue
                if line.startswith("E"):
                    self._waiting = None
            if line != "K":
                self.lines.append(line)
                self._rx.append(line)
        if not self.ready and now - self.opened > BOOT_S:
            self.ready = True               # firmware without the boot message
        if self._waiting and now > self._waiting[1]:
            self.lines.append("! no reply (timeout)")
            self._waiting = None
        if self._flat and self.ready and not self._waiting and self.send_tilt(0.0, 0.0):
            self._flat = False
        frame_pending = (self.bridge.waiting_ack
                         and now - self.bridge.last_send_time < self.bridge.timeout_s)
        if self.ready and not self._waiting and not self._flat and not frame_pending and self._jobs:
            kind, args = self._jobs.popleft()
            if kind in LATEST:
                args = self._latest.pop(kind, args)
            self._send_manual(command_for(kind, args), now)

    @property
    def units(self) -> tuple[int, int]:
        return self.model.units

    def servos(self):
        return self.model.at(time.monotonic())

    # ------------------------------------------------------------------ game
    def poll_rx(self) -> list[str]:
        out, self._rx = self._rx, []
        return out

    def send_tilt(self, pitch: float, roll: float) -> bool:
        if not self.ready or self._waiting:
            return False
        sent = self.bridge.send_tilt(pitch, roll)
        if sent:
            self.moved = True
            p, r = self.bridge.last_units
            self.model.apply(f"<{p},{r}>", time.monotonic())
        return sent

    # ------------------------------------------------------------------ manual
    def submit(self, kind: str, args: list) -> None:
        command_for(kind, args)                      # raises if it is not valid
        if kind in LATEST:
            new = kind not in self._latest
            self._latest[kind] = args
            if not new:
                return
        elif len(self._jobs) > 30:
            raise ValueError("too many commands waiting")
        self._jobs.append((kind, args))

    def _send_manual(self, cmd: str, now: float) -> None:
        self.port.write((cmd + "\n").encode("ascii"))
        if cmd != "?":
            self.moved = cmd != "X"
        self.model.apply(cmd, now)
        self.lines.append(f"> {cmd}")
        self._waiting = (cmd, now + REPLY_TIMEOUT_S)

    def cancel(self) -> None:
        """Forgets the commands waiting to be sent."""
        self._jobs.clear()
        self._latest.clear()

    def level(self, power: bool = False) -> None:
        """Forgets the waiting commands and leaves the platform flat. Released servos stay
        released unless power=True."""
        self.cancel()
        if self.moved or power:
            self._flat = True

    @property
    def idle(self) -> bool:
        return not self._jobs and self._waiting is None and not self._flat

    def close(self) -> None:
        try:
            if self.moved and not self.port.error:
                self.bridge.close()                  # <0,0>: leaves the board flat
            else:
                self.port.close()
        except Exception:
            pass
