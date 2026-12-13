"""Non-blocking UART bridge PC <-> Arduino (docs/SPEC.md, sections 3 and 6).

- Opens the port with timeout=0: no call ever blocks the 30 Hz loop.
- Stop-and-wait: after a frame, the next one is only sent when the Arduino
  answers "K\\n" or when timeout_comm (ms) has elapsed.
- send_tilt() receives REAL board degrees (output of control/pid.py) and sends
  the integer platform units the firmware expects:
      units = round(deg * units_per_deg), clamped to [-90, +90]
  units_per_deg comes from settings.yaml (serial.units_per_deg) and must be
  measured on the real platform.
- The pitch sign is flipped here: for the PC, pitch < 0 lowers the exit side
  (door d, +Y); for the firmware, pitch < 0 (TiltForward) lowers the side of
  the 3 entrances. Checked on the platform on 2026-12-13.

Note: opening the port resets the Arduino UNO (~2 s boot). Frames sent during
the boot are lost; the timeout makes the bridge retry on its own.
"""
import time

import serial

MAX_UNITS = 90  # firmware frame range [-90, +90] (arduino_firmware.ino, tiltSmooth)


class SerialBridge:
    def __init__(self, port, baud_rate: int = 115200, timeout_comm: float = 50.0,
                 *, units_per_deg: float, units_per_deg_pitch: float | None = None,
                 units_per_deg_roll: float | None = None) -> None:
        """port: name ("COM5") or an already open serial-like object (the GUI uses one that
        measures the reply time, and a fake one in demo mode).
        units_per_deg: firmware units per board degree. The two axes of the platform do not
        tilt the same (measured: 90 units = 9 deg in pitch, 12.5 deg in roll), so
        units_per_deg_pitch / units_per_deg_roll override it per axis when given."""
        self.units_per_deg = float(units_per_deg)
        self.units_per_deg_pitch = float(units_per_deg_pitch or units_per_deg)
        self.units_per_deg_roll = float(units_per_deg_roll or units_per_deg)
        if min(self.units_per_deg, self.units_per_deg_pitch, self.units_per_deg_roll) <= 0:
            raise ValueError("units_per_deg must be > 0")
        self.timeout_s = float(timeout_comm) / 1000.0

        self.waiting_ack = False      # a frame was sent and its "K" has not arrived yet
        self.last_send_time = 0.0
        self.acks_received = 0
        self.timeouts = 0             # frames sent without the previous ACK
        self.last_units = (0, 0)      # last (pitch, roll) sent, in units

        self._rx_buffer = b""
        self._port = port if hasattr(port, "write") else serial.Serial(
            port=port, baudrate=baud_rate, timeout=0, write_timeout=0, rtscts=False)

    # ------------------------------------------------------------------ RX
    def poll_rx(self) -> list[str]:
        """Reads available bytes without blocking; updates ACK state and returns complete lines."""
        waiting = self._port.in_waiting
        if waiting:
            self._rx_buffer += self._port.read(waiting)

        lines = []
        while b"\n" in self._rx_buffer:
            raw, self._rx_buffer = self._rx_buffer.split(b"\n", 1)
            line = raw.decode("ascii", errors="replace").strip()
            if not line:
                continue
            if line == "K":
                self.waiting_ack = False
                self.acks_received += 1
            lines.append(line)
        return lines

    # ------------------------------------------------------------------ TX
    def deg_to_units(self, deg: float, factor: float | None = None) -> int:
        units = round(float(deg) * (self.units_per_deg if factor is None else factor))
        return max(-MAX_UNITS, min(MAX_UNITS, units))

    def send_tilt(self, pitch: float, roll: float) -> bool:
        """Formats '<pitch,roll>\\n' (integer units) and sends if ACK received or timeout_comm elapsed."""
        self.poll_rx()
        now = time.monotonic()
        if self.waiting_ack:
            if now - self.last_send_time < self.timeout_s:
                return False
            self.timeouts += 1

        p_units = self.deg_to_units(-pitch, self.units_per_deg_pitch)   # opposite pitch sign in the firmware
        r_units = self.deg_to_units(roll, self.units_per_deg_roll)
        try:
            self._port.write(f"<{p_units},{r_units}>\n".encode("ascii"))
        except serial.SerialTimeoutException:
            return False  # TX buffer full: try again next cycle

        self.waiting_ack = True
        self.last_send_time = now
        self.last_units = (p_units, r_units)
        return True

    # --------------------------------------------------------------- close
    def close(self) -> None:
        """Safely closes the serial port."""
        if not self._port.is_open:
            return
        try:
            self._port.write(b"<0,0>\n")   # leave the board flat
            self._port.flush()
        except serial.SerialException:
            pass
        finally:
            self._port.close()
