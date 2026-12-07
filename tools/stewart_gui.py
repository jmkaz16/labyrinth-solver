"""Manual control GUI for the Stewart platform (firmware/src/main.cpp, MANUAL state).

Gives access to every firmware command:
  - buttons with the original moves (Home, Tilt*, Move*, Quadrant*, sequences)
  - tiltSmooth   I<pitch>,<roll>  (-90..90): sliders or ARROW keys
  - moveSmooth   M<pitch>,<roll>  (-90..90): sliders or W A S D
  - movePlatform P<x>,<y>         (0..180, 90 = centre): sliders
  - one servo    J<n>,<angle>     (calibration)
  - any raw command typed in the "Command" box (e.g. ?, <10,-5>, X)
Turn the keyboard on with the "Keyboard" button. Holding a key changes the value one step
at a time. SPACE = Home (and sliders to 0), ESC = release the servos (X).

These commands put the Arduino in MANUAL (no watchdog). It is a test tool: the control loop
(main.py) uses solver/comms/serial_bridge.py instead. Close the PlatformIO Serial Monitor first,
only one program can use the port.

From the repository root:
    python tools/stewart_gui.py                 # port from settings.yaml (serial.port), else auto
    python tools/stewart_gui.py --port COM4 --connect
    python tools/stewart_gui.py --dry-run       # no Arduino, only prints the commands
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable, Optional

try:
    import serial
    import serial.tools.list_ports
except ImportError:          # the dry-run mode works without pyserial
    serial = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "solver"))
from utils import load_config  # noqa: E402

KEY_STEP = 1                 # pitch/roll change per step while a key is held (-90..90 scale)
KEY_RATE_HZ = 30             # steps per second while a key is held
SEQUENCE_TIMEOUT_S = 6.0     # the longest firmware sequences take ~2.5 s

# Letter -> label (firmware runLetter)
COMMANDS = {
    "H": "Home (all at 90)", "U": "Up", "D": "Down", "X": "Release servos",
    "f": "Tilt forward", "b": "Tilt back", "l": "Tilt left", "r": "Tilt right",
    "F": "Move front", "B": "Move back", "L": "Move left", "R": "Move right",
    "a": "Rotate left", "d": "Rotate right", "s": "Rotate left-right",
    "1": "Quadrant 1", "2": "Quadrant 2", "3": "Quadrant 3", "4": "Quadrant 4",
    "S": "Square", "T": "Cross", "o": "Circle", "O": "Tilt rotation",
    "m": "Startup moves", "z": "Random moves",
}
BUTTON_GROUPS = [
    ("Positions", ["H", "U", "D", "X"]),
    ("Tilt", ["f", "b", "l", "r"]),
    ("Move", ["F", "B", "L", "R"]),
    ("Rotate", ["a", "d", "s"]),
    ("Quadrants", ["1", "2", "3", "4"]),
    ("Sequences", ["S", "T", "o", "O", "m", "z"]),
]


def _clamp(v: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(v))))


def list_ports() -> list[str]:
    return [] if serial is None else [p.device for p in serial.tools.list_ports.comports()]


def find_arduino_port() -> Optional[str]:
    """First port that looks like an Arduino (or the only one)."""
    if serial is None:
        return None
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb serial", "usb-serial", "wch")):
            return p.device
    return ports[0].device if len(ports) == 1 else None


# --------------------------------------------------------------------------- serial link
class ManualLink:
    """Line-based link for the manual commands. send() waits for 'K' or 'E,...';
    every received line is passed to on_line (the GUI log)."""

    def __init__(self, port: str, baud: int, on_line: Callable[[str], None], timeout: float = 3.0):
        if serial is None:
            raise RuntimeError("pyserial is missing:  pip install pyserial")
        self.port, self.timeout, self.on_line = port, timeout, on_line
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.ser = serial.Serial(port, baud, timeout=0.005)
        time.sleep(2.0)                      # the UNO resets when the port opens
        self._drain()

    def _read_line(self, deadline: float) -> Optional[str]:
        while True:
            nl = self._buf.find(b"\n")
            if nl >= 0:
                line = bytes(self._buf[:nl]).decode(errors="replace").strip()
                del self._buf[:nl + 1]
                return line
            if self.ser.in_waiting:
                self._buf.extend(self.ser.read(self.ser.in_waiting))
                continue
            if time.time() >= deadline:
                return None
            self._buf.extend(self.ser.read(1))

    def _drain(self) -> None:
        while (line := self._read_line(time.time())) is not None:
            if line:
                self.on_line(line)

    def send(self, cmd: str, timeout: Optional[float] = None) -> bool:
        with self._lock:
            self._drain()                    # late replies of the previous command
            self.ser.write((cmd.strip() + "\n").encode())
            self.on_line(f"> {cmd.strip()}")
            deadline = time.time() + (self.timeout if timeout is None else timeout)
            while (line := self._read_line(deadline)) is not None:
                if not line:
                    continue
                self.on_line(line)
                if line == "K":
                    return True
                if line.startswith("E"):
                    return False
            self.on_line("! no reply (timeout)")
            return False

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass


class DryRunLink(ManualLink):
    """Same interface without an Arduino: only logs the commands."""

    def __init__(self, on_line: Callable[[str], None]):    # noqa: D107 (no serial port)
        self.port, self.on_line = "DRY-RUN", on_line

    def send(self, cmd: str, timeout: Optional[float] = None) -> bool:
        self.on_line(f"> {cmd.strip()}")
        self.on_line("K")
        return True

    def close(self) -> None:
        pass


def command_for(kind: str, args: tuple) -> tuple[str, Optional[float]]:
    """GUI action -> (firmware command, reply timeout)."""
    if kind == "cmd":
        return args[0], SEQUENCE_TIMEOUT_S
    if kind == "raw":
        return args[0], SEQUENCE_TIMEOUT_S
    if kind == "tilt":
        return f"I{_clamp(args[0], -90, 90)},{_clamp(args[1], -90, 90)}", None
    if kind == "move":
        return f"M{_clamp(args[0], -90, 90)},{_clamp(args[1], -90, 90)}", None
    if kind == "plat":
        return f"P{_clamp(args[0], 0, 180)},{_clamp(args[1], 0, 180)}", None
    if kind == "servo":
        return f"J{int(args[0])},{_clamp(args[1], 0, 180)}", None
    raise ValueError(f"unknown action {kind!r}")


# --------------------------------------------------------------------------- GUI
class StewartGUI:
    def __init__(self, root: tk.Tk, port: str | None, baud: int, dry_run: bool):
        self.root = root
        self.baud = baud
        self.link: ManualLink | None = None
        self.log_q: queue.Queue[str] = queue.Queue()
        self.ui_q: queue.Queue[tuple[str, str]] = queue.Queue()   # (button text, status) from threads

        # Worker thread talking to the Arduino (the window never freezes).
        # Continuous actions (sliders/keys) only send their latest value.
        self.jobs: queue.Queue = queue.Queue()
        self.latest: dict[str, tuple] = {}
        self.latest_lock = threading.Lock()
        threading.Thread(target=self._worker, daemon=True).start()

        root.title("Stewart platform")
        self._build(port, dry_run)
        self._bind_keys()
        self._poll_log()

    # ------------------------------------------------------------------ layout
    def _build(self, port, dry_run):
        pad = dict(padx=4, pady=3)

        top = ttk.Frame(self.root)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="Port:").pack(side="left")
        self.port_var = tk.StringVar(value=port or find_arduino_port() or "")
        self.port_box = ttk.Combobox(top, textvariable=self.port_var, width=10, values=list_ports())
        self.port_box.pack(side="left", padx=4)
        ttk.Button(top, text="↻", width=3, command=self._refresh_ports).pack(side="left")
        self.dry_var = tk.BooleanVar(value=dry_run)
        ttk.Checkbutton(top, text="No Arduino (dry run)", variable=self.dry_var).pack(side="left", padx=6)
        self.conn_btn = ttk.Button(top, text="Connect", command=self._toggle_connect)
        self.conn_btn.pack(side="left", padx=4)
        self.status_var = tk.StringVar(value="Disconnected")
        ttk.Label(top, textvariable=self.status_var, foreground="gray").pack(side="left", padx=8)

        self.kb_on = False
        self.kb_btn = tk.Button(top, text="Keyboard: OFF", width=14, bg="#d9d9d9",
                                command=self._toggle_keyboard)
        self.kb_btn.pack(side="right", padx=4)
        ttk.Label(top, text="steps/s").pack(side="right")
        self.rate_var = tk.IntVar(value=KEY_RATE_HZ)
        ttk.Spinbox(top, from_=1, to=60, width=4, textvariable=self.rate_var).pack(side="right", padx=2)

        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, **pad)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        for title, letters in BUTTON_GROUPS:
            box = ttk.LabelFrame(left, text=title)
            box.pack(fill="x", pady=2)
            for i, c in enumerate(letters):
                ttk.Button(box, text=f"{COMMANDS[c]}  [{c}]", width=20, takefocus=0,
                           command=lambda c=c: self.submit("cmd", c)
                           ).grid(row=i // 2, column=i % 2, padx=2, pady=1, sticky="ew")

        self.tilt_p, self.tilt_r = tk.IntVar(value=0), tk.IntVar(value=0)
        self._slider_pair(right, "Tilt - tiltSmooth I   (arrow keys)", self.tilt_p, self.tilt_r,
                          ("Pitch  (- front)", "Roll  (- left)"), -90, 90,
                          lambda: self.submit("tilt", self.tilt_p.get(), self.tilt_r.get()))

        self.move_p, self.move_r = tk.IntVar(value=0), tk.IntVar(value=0)
        self._slider_pair(right, "Shift x/y - moveSmooth M   (W A S D)", self.move_p, self.move_r,
                          ("X  (- front)", "Y  (+ right)"), -90, 90,
                          lambda: self.submit("move", self.move_p.get(), self.move_r.get()))

        self.plat_x, self.plat_y = tk.IntVar(value=90), tk.IntVar(value=90)
        self._slider_pair(right, "movePlatform P (x, y)   90 = centre", self.plat_x, self.plat_y,
                          ("X", "Y"), 0, 180,
                          lambda: self.submit("plat", self.plat_x.get(), self.plat_y.get()))

        box = ttk.LabelFrame(right, text="One servo (J)")
        box.pack(fill="x", pady=2)
        ttk.Label(box, text="Servo").pack(side="left", padx=4)
        self.srv_n = tk.IntVar(value=1)
        ttk.Spinbox(box, from_=1, to=6, width=3, textvariable=self.srv_n, state="readonly").pack(side="left")
        self.srv_a = tk.IntVar(value=90)
        ttk.Scale(box, from_=0, to=180, variable=self.srv_a, length=200, takefocus=0,
                  command=lambda _=None: self.srv_a.set(round(float(self.srv_a.get())))
                  ).pack(side="left", padx=6)
        ttk.Label(box, textvariable=self.srv_a, width=4).pack(side="left")
        ttk.Button(box, text="Send", takefocus=0,
                   command=lambda: self.submit("servo", self.srv_n.get(), self.srv_a.get())
                   ).pack(side="left", padx=4)
        ttk.Button(box, text="State [?]", takefocus=0,
                   command=lambda: self.submit("raw", "?")).pack(side="left", padx=4)

        raw = ttk.Frame(right)
        raw.pack(fill="x", pady=(6, 2))
        ttk.Label(raw, text="Command:").pack(side="left")
        self.raw_var = tk.StringVar()
        self.raw_entry = ttk.Entry(raw, textvariable=self.raw_var)
        self.raw_entry.pack(side="left", fill="x", expand=True, padx=4)
        self.raw_entry.bind("<Return>", self._send_raw)
        ttk.Button(raw, text="Send", command=self._send_raw).pack(side="left")

        self.log = tk.Text(right, height=10, width=60, state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)
        ttk.Label(right, foreground="gray",
                  text="Keyboard ON:  arrows = tilt   WASD = shift   SPACE = Home   ESC = release"
                  ).pack(anchor="w")

    def _slider_pair(self, parent, title, var_a, var_b, labels, lo, hi, on_change):
        box = ttk.LabelFrame(parent, text=title)
        box.pack(fill="x", pady=2)
        for row, (var, label) in enumerate(((var_a, labels[0]), (var_b, labels[1]))):
            ttk.Label(box, text=label, width=18).grid(row=row, column=0, sticky="w", padx=4)

            def changed(_=None, var=var):
                v = round(float(var.get()))
                if v != var.get():
                    var.set(v)
                on_change()

            ttk.Scale(box, from_=lo, to=hi, variable=var, length=260, takefocus=0,
                      command=changed).grid(row=row, column=1, padx=4)
            ttk.Label(box, textvariable=var, width=4).grid(row=row, column=2)
        centre = 0 if lo < 0 else 90

        def reset():
            var_a.set(centre)
            var_b.set(centre)
            on_change()

        ttk.Button(box, text="Centre", takefocus=0, command=reset).grid(row=0, column=3, rowspan=2, padx=6)

    # ---------------------------------------------------------------- keyboard
    def _bind_keys(self):
        self.key_map = {                                    # key -> (variable, direction)
            "Up": (self.tilt_p, -1), "Down": (self.tilt_p, +1),
            "Left": (self.tilt_r, -1), "Right": (self.tilt_r, +1),
            "w": (self.move_p, -1), "s": (self.move_p, +1),
            "a": (self.move_r, -1), "d": (self.move_r, +1),
        }
        self.held: set[str] = set()
        self.root.bind("<KeyPress>", self._key_down)
        self.root.bind("<KeyRelease>", self._key_up)
        self.root.bind("<FocusOut>", lambda e: self.held.clear())
        self.root.bind("<space>", self._key_home)
        self.root.bind("<Escape>", lambda e: self.submit("cmd", "X"))
        self._key_tick()

    def _toggle_keyboard(self):
        self.kb_on = not self.kb_on
        self.held.clear()
        self.kb_btn.config(text="Keyboard: ON" if self.kb_on else "Keyboard: OFF",
                           bg="#7bd389" if self.kb_on else "#d9d9d9")
        if self.kb_on:
            self.root.focus_set()                           # leave the text boxes

    @staticmethod
    def _typing(event) -> bool:
        return isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox))

    @staticmethod
    def _key_name(event) -> str:
        k = event.keysym
        return k.lower() if len(k) == 1 else k

    def _key_down(self, event):
        if not self.kb_on or self._typing(event):
            return None
        k = self._key_name(event)
        if k in self.key_map:
            self.held.add(k)
            return "break"
        return None

    def _key_up(self, event):
        self.held.discard(self._key_name(event))

    def _key_tick(self):
        """While keys are held, move KEY_STEP on every tick."""
        changed = set()
        for k in list(self.held):
            var, sign = self.key_map[k]
            new = max(-90, min(90, var.get() + sign * KEY_STEP))
            if new != var.get():
                var.set(new)
                changed.add("tilt" if var in (self.tilt_p, self.tilt_r) else "move")
        if "tilt" in changed:
            self.submit("tilt", self.tilt_p.get(), self.tilt_r.get())
        if "move" in changed:
            self.submit("move", self.move_p.get(), self.move_r.get())
        try:
            rate = max(1, min(60, int(self.rate_var.get())))
        except (tk.TclError, ValueError):
            rate = KEY_RATE_HZ
        self.root.after(int(1000 / rate), self._key_tick)

    def _key_home(self, event):
        if not self.kb_on or self._typing(event):
            return None
        self.held.clear()
        for v in (self.tilt_p, self.tilt_r, self.move_p, self.move_r):
            v.set(0)
        self.plat_x.set(90)
        self.plat_y.set(90)
        self.submit("cmd", "H")
        return "break"

    # -------------------------------------------------------------- connection
    def _refresh_ports(self):
        self.port_box["values"] = list_ports()

    def _toggle_connect(self):
        if self.link:
            link, self.link = self.link, None
            self.jobs.put(("close", link))
            self.conn_btn.config(text="Connect")
            self.status_var.set("Disconnected")
            return
        self.conn_btn.config(state="disabled")
        self.status_var.set("Connecting...")
        threading.Thread(target=self._connect, args=(self.port_var.get().strip(), self.dry_var.get()),
                         daemon=True).start()

    def _connect(self, port, dry):
        try:
            if dry:
                link = DryRunLink(self.log_q.put)
            else:
                port = port or find_arduino_port()
                if not port:
                    raise RuntimeError("Arduino not found, choose the port (e.g. COM4)")
                link = ManualLink(port, self.baud, self.log_q.put)
        except Exception as exc:                            # busy port, missing pyserial...
            self.log_q.put(f"! Cannot connect: {exc}")
            self.ui_q.put(("Connect", "Disconnected"))           # tkinter only from the main thread
            return
        self.link = link
        self.log_q.put(f"# connected to {link.port}. Press Home (SPACE) to power the servos.")
        self.ui_q.put(("Disconnect", f"Connected ({link.port})"))

    # ---------------------------------------------------------- background send
    def submit(self, kind, *args):
        if not self.link:
            self.log_q.put("! not connected")
            return
        if kind in ("tilt", "move", "plat", "servo"):
            with self.latest_lock:
                already = kind in self.latest
                self.latest[kind] = args
            if not already:
                self.jobs.put(("latest", kind))
        else:
            self.jobs.put((kind, args))

    def _worker(self):
        while True:
            kind, payload = self.jobs.get()
            if kind == "close":
                payload.close()
                continue
            link = self.link
            if kind == "latest":
                with self.latest_lock:
                    args = self.latest.pop(payload, None)
                kind = payload
            else:
                args = payload
            if not link or args is None:
                continue
            try:
                cmd, timeout = command_for(kind, args)
                link.send(cmd, timeout)
            except Exception as exc:                        # cable unplugged, etc.
                self.log_q.put(f"! error: {exc}")

    def _send_raw(self, _=None):
        cmd = self.raw_var.get().strip()
        if cmd:
            self.submit("raw", cmd)
            self.raw_var.set("")

    def _poll_log(self):
        while not self.ui_q.empty():
            button, status = self.ui_q.get_nowait()
            self.conn_btn.config(state="normal", text=button)
            self.status_var.set(status)
        lines = []
        while not self.log_q.empty():
            lines.append(self.log_q.get_nowait())
        if lines:
            self.log.config(state="normal")
            self.log.insert("end", "\n".join(lines) + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 500:
                self.log.delete("1.0", "100.0")
            self.log.see("end")
            self.log.config(state="disabled")
        self.root.after(50, self._poll_log)


def main() -> int:
    serial_cfg = load_config().get("serial", {})
    ap = argparse.ArgumentParser(description="Manual control GUI for the Stewart platform")
    ap.add_argument("--port", default=serial_cfg.get("port"), help="e.g. COM4 (default: settings.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="no Arduino, only print the commands")
    ap.add_argument("--connect", action="store_true", help="connect when the window opens")
    args = ap.parse_args()

    root = tk.Tk()
    gui = StewartGUI(root, args.port, int(serial_cfg.get("baud_rate", 115200)), args.dry_run)
    if args.connect or args.dry_run:
        root.after(100, gui._toggle_connect)
    root.mainloop()
    if gui.link:
        gui.link.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
