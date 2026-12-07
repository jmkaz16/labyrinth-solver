"""Unit tests for solver/control/pid.py (docs/architecture.md, sections 1 and 6).

Run from the repository root:
    python -m unittest tests.test_pid -v
(also works with pytest if installed: python -m pytest tests/test_pid.py)

No camera, Arduino or serial port needed.
"""
import math
import sys
import unittest
from pathlib import Path

SOLVER_DIR = Path(__file__).resolve().parents[1] / "solver"
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from control.pid import compute_tilt, reset_pid  # noqa: E402
from utils import load_config  # noqa: E402

DT = 1.0 / 30.0  # 30 Hz control loop (SPEC section 3)


def make_config(kp=0.08, ki=0.005, kd=0.04, max_tilt=15.0):
    gains = {"kp": kp, "ki": ki, "kd": kd}
    return {"control": {"max_tilt_deg": max_tilt,
                        "pid_x": dict(gains), "pid_y": dict(gains)}}


class TestSignConventions(unittest.TestCase):
    """SPEC section 1: +X -> roll > 0, +Y -> pitch < 0."""

    def setUp(self):
        reset_pid()
        self.cfg = make_config()

    def test_target_right_gives_positive_roll(self):
        pitch, roll = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        self.assertGreater(roll, 0)
        self.assertAlmostEqual(pitch, 0.0)

    def test_target_left_gives_negative_roll(self):
        pitch, roll = compute_tilt((200, 100), (0, 0), (100, 100), DT, self.cfg)
        self.assertLess(roll, 0)
        self.assertAlmostEqual(pitch, 0.0)

    def test_target_down_gives_negative_pitch(self):
        pitch, roll = compute_tilt((100, 100), (0, 0), (100, 200), DT, self.cfg)
        self.assertLess(pitch, 0)
        self.assertAlmostEqual(roll, 0.0)

    def test_target_up_gives_positive_pitch(self):
        pitch, roll = compute_tilt((100, 200), (0, 0), (100, 100), DT, self.cfg)
        self.assertGreater(pitch, 0)
        self.assertAlmostEqual(roll, 0.0)

    def test_on_target_and_still_gives_zero(self):
        self.assertEqual(compute_tilt((320, 330), (0, 0), (320, 330), DT, self.cfg), (0.0, 0.0))


class TestTerms(unittest.TestCase):

    def setUp(self):
        reset_pid()

    def test_proportional_only(self):
        cfg = make_config(kp=0.1, ki=0.0, kd=0.0)
        pitch, roll = compute_tilt((100, 100), (0, 0), (130, 80), DT, cfg)
        self.assertAlmostEqual(roll, 0.1 * 30)
        self.assertAlmostEqual(pitch, -0.1 * -20)

    def test_derivative_damps_motion_toward_target(self):
        cfg = make_config(kp=0.0, ki=0.0, kd=0.05)
        # Marble already moving right at 100 px/s: D term must brake it (roll < 0)
        _, roll = compute_tilt((100, 100), (100, 0), (200, 100), DT, cfg)
        self.assertAlmostEqual(roll, -5.0)
        # Moving down at 100 px/s: brake means tilting toward -Y -> pitch > 0
        pitch, _ = compute_tilt((100, 100), (0, 100), (100, 200), DT, cfg)
        self.assertAlmostEqual(pitch, 5.0)

    def test_integral_accumulates_and_reset_clears_it(self):
        cfg = make_config(kp=0.0, ki=1.0, kd=0.0)
        for _ in range(30):  # 1 s with a constant 2 px error
            _, roll = compute_tilt((100, 100), (0, 0), (102, 100), DT, cfg)
        self.assertAlmostEqual(roll, 2.0, places=6)
        reset_pid()
        _, roll = compute_tilt((100, 100), (0, 0), (100, 100), DT, cfg)
        self.assertEqual(roll, 0.0)

    def test_zero_dt_does_not_integrate(self):
        cfg = make_config(kp=0.0, ki=1.0, kd=0.0)
        for _ in range(10):
            pitch, roll = compute_tilt((0, 0), (0, 0), (50, 50), 0.0, cfg)
        self.assertEqual((pitch, roll), (0.0, 0.0))

    def test_axes_are_decoupled(self):
        cfg = make_config()
        _, roll_alone = compute_tilt((100, 100), (0, 0), (150, 100), DT, cfg)
        reset_pid()
        _, roll_with_y = compute_tilt((100, 100), (0, 40), (150, 300), DT, cfg)
        self.assertAlmostEqual(roll_alone, roll_with_y)


class TestSaturation(unittest.TestCase):

    def setUp(self):
        reset_pid()

    def test_output_clamped_to_max_tilt(self):
        cfg = make_config()
        pitch, roll = compute_tilt((0, 0), (0, 0), (640, 661), DT, cfg)
        self.assertEqual(roll, 15.0)
        self.assertEqual(pitch, -15.0)
        pitch, roll = compute_tilt((640, 661), (0, 0), (0, 0), DT, cfg)
        self.assertEqual(roll, -15.0)
        self.assertEqual(pitch, 15.0)

    def test_clamp_uses_config_value(self):
        cfg = make_config(max_tilt=5.0)
        pitch, roll = compute_tilt((0, 0), (0, 0), (640, 661), DT, cfg)
        self.assertEqual((pitch, roll), (-5.0, 5.0))

    def test_anti_windup(self):
        """After 10 s stuck far from the target, the output must leave the limit quickly
        once the marble passes the target (no big integral to unwind)."""
        cfg = make_config(kp=0.08, ki=0.5, kd=0.0)
        for _ in range(300):
            compute_tilt((0, 100), (0, 0), (400, 100), DT, cfg)
        # Marble now 20 px past the target: roll must already be negative
        _, roll = compute_tilt((420, 100), (0, 0), (400, 100), DT, cfg)
        self.assertLess(roll, 0)


class TestClosedLoop(unittest.TestCase):
    """Rolling marble on a tilted board, 30 Hz: the PID must bring it to the target."""

    PX_PER_MM = 2.6915      # SPEC section 2
    G_MM_S2 = 9810.0
    ROLLING = 5.0 / 7.0     # solid sphere rolling without slipping

    def simulate(self, cfg, start, target, seconds=8.0):
        reset_pid()
        x, y = map(float, start)
        vx = vy = 0.0
        for _ in range(int(seconds / DT)):
            pitch, roll = compute_tilt((x, y), (vx, vy), target, DT, cfg)
            a = self.ROLLING * self.G_MM_S2 * self.PX_PER_MM
            vx += a * math.sin(math.radians(roll)) * DT
            vy += a * math.sin(math.radians(-pitch)) * DT   # pitch < 0 -> +Y
            x += vx * DT
            y += vy * DT
        return x, y, vx, vy

    def test_reaches_target_with_settings_yaml_gains(self):
        cfg = load_config()
        target = (400, 450)
        x, y, vx, vy = self.simulate(cfg, (100, 100), target)
        tol = float(cfg["planning"]["goal_tolerance_px"])
        self.assertLess(math.hypot(x - target[0], y - target[1]), tol)
        self.assertLess(math.hypot(vx, vy), 20.0)


class TestSettingsYaml(unittest.TestCase):
    """settings.yaml must provide everything compute_tilt reads."""

    def test_control_section_has_pid_keys(self):
        control = load_config()["control"]
        self.assertGreater(float(control["max_tilt_deg"]), 0)
        for axis in ("pid_x", "pid_y"):
            for k in ("kp", "ki", "kd"):
                self.assertGreaterEqual(float(control[axis][k]), 0.0)


if __name__ == "__main__":
    unittest.main()
