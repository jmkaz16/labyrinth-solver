"""Hardware test: measure serial.units_per_deg and check tilt signs (docs/architecture.md, section 1).

Needs the real platform (Arduino + PCA9685 + servos powered) and a phone with a
level / inclinometer app. No camera needed.

    # from the repository root
    python tests/test_units_per_deg.py                 # port from settings.yaml
    python tests/test_units_per_deg.py --port COM5 --units 60

What it does:
  1. Opens the port with comms.serial_bridge.SerialBridge and levels the board.
  2. Tilts the board with +units / -units on pitch and on roll, one at a time.
     Frames are streamed at 30 Hz (like main.py), so the 250 ms watchdog does
     not level the board while you measure.
  3. For each pose you type the angle you read on the phone and which side
     went down. It checks the signs against the SPEC:
        roll  > 0 -> RIGHT side down      pitch < 0 -> FRONT side down
     ("front" = bottom of the camera image, +Y; "right" = right of the image, +X)
  4. Prints units_per_deg for each axis. It does NOT write settings.yaml:
     copy the value into serial.units_per_deg yourself.

Run with unittest it only checks the calculations (no hardware):
    python -m unittest tests.test_units_per_deg -v
"""
import argparse
import sys
import threading
import time
import unittest
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parents[1] / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from utils import load_config  # noqa: E402

FRAME_PERIOD_S = 1.0 / 30.0  # same rate as the control loop
BOOT_WAIT_S = 2.5            # the UNO resets when the port is opened
MAX_ASYMMETRY = 0.15         # warn if +/- measurements differ more than 15 %

# Expected lower side for each pose (SPEC section 1)
EXPECTED_SIDE = {
    ("pitch", +1): "back",
    ("pitch", -1): "front",
    ("roll", +1): "right",
    ("roll", -1): "left",
}
SIDE_KEYS = {"f": "front", "b": "back", "l": "left", "r": "right"}


# ----------------------------------------------------------------- calculations
def parse_angle(text: str) -> float | None:
    """Phone reading in degrees ('4,5' or '4.5'). Returns |angle| or None if invalid / zero."""
    try:
        value = abs(float(text.strip().replace(",", ".")))
    except ValueError:
        return None
    return value if value > 0 else None


def units_per_deg(units: int, angle_pos_deg: float, angle_neg_deg: float) -> tuple[float, float]:
    """Returns (units_per_deg, asymmetry) for one axis from the +units and -units readings."""
    mean_angle = (angle_pos_deg + angle_neg_deg) / 2.0
    asymmetry = abs(angle_pos_deg - angle_neg_deg) / mean_angle
    return units / mean_angle, asymmetry


# ----------------------------------------------------------------- hardware run
def hold_and_ask(bridge, pitch_units: int, roll_units: int, prompt: str) -> str:
    """Streams <pitch,roll> at 30 Hz until the user answers the prompt."""
    answer = {}
    reader = threading.Thread(target=lambda: answer.setdefault("text", input(prompt)), daemon=True)
    reader.start()
    while reader.is_alive():
        for line in bridge.poll_rx():
            if line.startswith("E,"):
                print(f"\n  [Arduino] {line}")
        bridge.send_tilt(pitch_units, roll_units)
        time.sleep(FRAME_PERIOD_S)
    return answer["text"]


def ask_angle(bridge, p: int, r: int, label: str) -> float:
    while True:
        value = parse_angle(hold_and_ask(bridge, p, r, f"  {label}: degrees shown on the phone? "))
        if value is not None:
            return value
        print("  Type a non-zero number (for example 5.2).")


def ask_side(bridge, p: int, r: int) -> str:
    while True:
        key = hold_and_ask(bridge, p, r,
                           "  Which side went DOWN? [f]ront (bottom of the image) / [b]ack / "
                           "[l]eft / [r]ight: ").strip().lower()[:1]
        if key in SIDE_KEYS:
            return SIDE_KEYS[key]
        print("  Answer f, b, l or r.")


def run_hardware(port: str, baud: int, timeout_comm: float, units: int) -> int:
    from comms.serial_bridge import SerialBridge

    # units_per_deg = 1 -> send_tilt() values are sent as raw firmware units
    bridge = SerialBridge(port, baud, timeout_comm, units_per_deg=1.0)
    try:
        print(f"Port {port} open, waiting for the Arduino to boot...")
        t_end = time.monotonic() + BOOT_WAIT_S
        while time.monotonic() < t_end:
            for line in bridge.poll_rx():
                print(f"  [Arduino] {line}")
            time.sleep(0.05)

        print("\n1) Platform FLAT. Put the phone in the centre of the board and zero its level")
        print("   (or write down its reading: the next measurements are relative to it).")
        hold_and_ask(bridge, 0, 0, "   Press Enter when ready... ")

        readings, sign_errors = {}, []
        step = 2
        for axis in ("pitch", "roll"):
            for sign in (+1, -1):
                p = sign * units if axis == "pitch" else 0
                r = sign * units if axis == "roll" else 0
                print(f"\n{step}) Sending <{p},{r}>  ({axis} {'+' if sign > 0 else '-'}{units} units)")
                step += 1
                readings[(axis, sign)] = ask_angle(bridge, p, r, axis)
                side = ask_side(bridge, p, r)
                expected = EXPECTED_SIDE[(axis, sign)]
                if side != expected:
                    sign_errors.append(f"{axis} {'+' if sign > 0 else '-'}: '{side}' went down, "
                                       f"SPEC expects '{expected}'")
                hold_and_ask(bridge, 0, 0, "  Back to flat. Press Enter to continue... ")

        print("\n================ RESULT ================")
        values = []
        for axis in ("pitch", "roll"):
            upd, asym = units_per_deg(units, readings[(axis, +1)], readings[(axis, -1)])
            values.append(upd)
            print(f"  {axis:5s}: +{readings[(axis, +1)]:.1f} deg / -{readings[(axis, -1)]:.1f} deg"
                  f"  ->  units_per_deg = {upd:.2f}")
            if asym > MAX_ASYMMETRY:
                print(f"         WARNING: + and - differ by {asym:.0%}. Check the servo centring"
                      " (SERVO_OFFSET_US in settings.h).")
        mean = sum(values) / len(values)
        print(f"\n  Value for settings.yaml ->  serial.units_per_deg: {mean:.1f}")
        if abs(values[0] - values[1]) / mean > MAX_ASYMMETRY:
            print("  WARNING: pitch and roll give quite different factors; one per axis may be needed.")
        max_deg = 90 / mean
        print(f"  Real maximum tilt with 90 units: ~{max_deg:.1f} deg")

        if sign_errors:
            print("\n  WRONG SIGNS:")
            for err in sign_errors:
                print(f"   - {err}")
            return 1
        print("\n  Signs match the SPEC.")
        return 0
    finally:
        bridge.close()  # sends <0,0> and closes the port


# ----------------------------------------------------------------- unit tests (no hardware)
class TestCalculations(unittest.TestCase):

    def test_symmetric_readings(self):
        upd, asym = units_per_deg(60, 6.0, 6.0)
        self.assertAlmostEqual(upd, 10.0)
        self.assertAlmostEqual(asym, 0.0)

    def test_asymmetric_readings_use_the_mean(self):
        upd, asym = units_per_deg(60, 5.0, 7.0)
        self.assertAlmostEqual(upd, 10.0)
        self.assertAlmostEqual(asym, 2.0 / 6.0)

    def test_parse_angle_accepts_comma_and_sign(self):
        self.assertEqual(parse_angle("5,5"), 5.5)
        self.assertEqual(parse_angle(" -4.25 "), 4.25)

    def test_parse_angle_rejects_bad_input(self):
        self.assertIsNone(parse_angle("abc"))
        self.assertIsNone(parse_angle("0"))
        self.assertIsNone(parse_angle(""))

    def test_expected_sides_follow_spec(self):
        # SPEC: roll > 0 lowers the right side, pitch < 0 lowers the front
        self.assertEqual(EXPECTED_SIDE[("roll", +1)], "right")
        self.assertEqual(EXPECTED_SIDE[("pitch", -1)], "front")


def main() -> int:
    serial_cfg = load_config().get("serial", {})
    parser = argparse.ArgumentParser(description="Measure serial.units_per_deg on the real platform.")
    parser.add_argument("--port", default=serial_cfg.get("port", "COM3"))
    parser.add_argument("--units", type=int, default=60,
                        help="units sent on each axis (1-90, default 60)")
    args = parser.parse_args()
    if not 1 <= args.units <= 90:
        parser.error("--units must be between 1 and 90")
    return run_hardware(args.port, int(serial_cfg.get("baud_rate", 115200)),
                        float(serial_cfg.get("timeout_comm", 50)), args.units)


if __name__ == "__main__":
    sys.exit(main())
