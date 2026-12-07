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

from control.pid import compute_tilt, desired_velocity, reset_output, reset_pid, smooth_output  # noqa: E402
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

    def simulate(self, cfg, start, target, seconds=8.0, delay_frames=0, stiction_deg=0.0):
        """delay_frames: camera + servo latency. stiction_deg: a stopped marble does not move
        with a smaller tilt, and a rolling one loses 0.3 deg worth of acceleration (friction)."""
        reset_pid()
        reset_output()
        queue = [(0.0, 0.0)] * delay_frames
        self.peak = 0.0                                          # highest speed (px/s)
        a = self.ROLLING * self.G_MM_S2 * self.PX_PER_MM
        x, y = map(float, start)
        vx = vy = 0.0
        for _ in range(int(seconds / DT)):
            queue.append(compute_tilt((x, y), (vx, vy), target, DT, cfg))
            pitch, roll = queue.pop(0)
            new_v = []
            for v, tilt in ((vx, roll), (vy, -pitch)):          # pitch < 0 -> +Y
                if stiction_deg > 0.0 and abs(v) < 5.0 and abs(tilt) < stiction_deg:
                    new_v.append(0.0)
                    continue
                acc = a * math.sin(math.radians(tilt))
                if stiction_deg > 0.0:
                    acc -= math.copysign(a * math.sin(math.radians(0.3)), v if v else tilt)
                new_v.append(v + acc * DT)
            vx, vy = new_v
            x += vx * DT
            y += vy * DT
            self.peak = max(self.peak, math.hypot(vx, vy))
        return x, y, vx, vy

    def test_reaches_target_with_settings_yaml_gains(self):
        cfg = load_config()
        target = (400, 450)
        x, y, vx, vy = self.simulate(cfg, (100, 100), target, seconds=20.0)
        self.assertLess(math.hypot(x - target[0], y - target[1]),
                        float(cfg["game"]["door_radius_px"]))
        self.assertLess(math.hypot(vx, vy), 20.0)

    def test_settings_yaml_gains_tolerate_latency_and_friction(self):
        # Camera + servo latency (200 ms) and a marble that needs 1 deg to start rolling:
        # the loop must still bring it to the target (within the door radius that ends a leg),
        # at a gentle speed and without oscillating.
        cfg = load_config()
        target = (400, 450)
        cruise = float(cfg["control"].get("cruise_speed_px_s", 80.0))
        for start in ((100, 100), (600, 100), (390, 440), (130, 44)):
            x, y, vx, vy = self.simulate(cfg, start, target, seconds=30.0, delay_frames=6,
                                         stiction_deg=1.0)
            peak = self.peak
            self.assertLess(math.hypot(x - target[0], y - target[1]),
                            float(cfg["game"]["door_radius_px"]), f"start {start}")
            self.assertLess(math.hypot(vx, vy), 20.0, f"start {start}")
            self.assertLess(peak, 3.0 * cruise, f"start {start}: too fast")

    def test_settings_yaml_moves_a_stuck_marble(self):
        # Real run: marble 73 px from the target, the PID asked 0.44 deg and it never moved.
        cfg = load_config()
        weak = {"control": dict(cfg["control"], mode="position", min_tilt_deg=0.0,
                                pid_x={"kp": 0.006, "ki": 0.0, "kd": 0.008},
                                pid_y={"kp": 0.006, "ki": 0.0, "kd": 0.008})}
        start, target = (130, 44), (122, 117)
        x, y, _, _ = self.simulate(weak, start, target, seconds=5.0, stiction_deg=1.0)
        self.assertAlmostEqual(y, 44.0, delta=1.0)               # stuck
        x, y, _, _ = self.simulate(cfg, start, target, seconds=5.0, stiction_deg=1.0)
        self.assertLess(abs(y - target[1]), 30.0)                # the yaml settings get there

    def test_position_mode_kick_moves_a_stuck_marble(self):
        cfg = load_config()
        pos = {"control": dict(cfg["control"], mode="position")}
        x, y, _, _ = self.simulate(pos, (130, 44), (122, 117), seconds=5.0, stiction_deg=1.0)
        self.assertLess(abs(y - 117), 30.0)


class TestVelocityMode(unittest.TestCase):
    """control.mode = velocity: the target is a range and the marble is asked for a speed."""

    def setUp(self):
        reset_pid()
        reset_output()
        self.cfg = {"control": {"mode": "velocity", "max_tilt_deg": 5.0, "kv": 0.01,
                                "cruise_speed_px_s": 80.0, "approach_gain": 1.5,
                                "target_radius_px": 20.0, "breakaway_rate_deg_s": 3.0,
                                "stuck_speed_px_s": 15.0}}

    def test_desired_velocity(self):
        c = self.cfg["control"]
        self.assertEqual(desired_velocity((100, 100), (110, 100), c), (0.0, 0.0))   # in range
        vx, vy = desired_velocity((100, 100), (400, 100), c)
        self.assertAlmostEqual(vx, 80.0)                                             # cruise
        self.assertAlmostEqual(vy, 0.0)
        vx, _ = desired_velocity((100, 100), (150, 100), c)
        self.assertAlmostEqual(vx, 1.5 * 30.0)                                       # slowing down

    def test_signs(self):
        # moving marble (no breakaway): target right -> roll > 0, target down -> pitch < 0
        pitch, roll = compute_tilt((100, 100), (20, 0), (400, 100), DT, self.cfg)
        self.assertGreater(roll, 0.0)
        pitch, roll = compute_tilt((100, 100), (0, 20), (100, 400), DT, self.cfg)
        self.assertLess(pitch, 0.0)

    def test_too_fast_toward_the_target_brakes(self):
        pitch, roll = compute_tilt((100, 100), (300, 0), (400, 100), DT, self.cfg)
        self.assertLess(roll, 0.0)

    def test_inside_the_range_only_brakes(self):
        _, roll = compute_tilt((100, 100), (0, 0), (110, 100), DT, self.cfg)
        self.assertEqual(roll, 0.0)
        reset_output()
        _, roll = compute_tilt((100, 100), (-30, 0), (110, 100), DT, self.cfg)
        self.assertGreater(roll, 0.0)                    # opposes the motion, not the error

    def test_breakaway_grows_while_stuck_and_goes_when_it_rolls(self):
        rolls = [compute_tilt((100, 100), (0, 0), (110 + 100, 100), DT, self.cfg)[1] for _ in range(30)]
        self.assertGreater(rolls[-1], rolls[0] + 2.0)    # 1 s stuck: about +3 deg more
        _, roll = compute_tilt((100, 100), (60, 0), (210, 100), DT, self.cfg)
        self.assertLess(roll, 0.5)                       # it rolls: the extra tilt is gone


class TestSettingsYaml(unittest.TestCase):
    """settings.yaml must provide everything compute_tilt reads."""

    def test_control_section_has_pid_keys(self):
        control = load_config()["control"]
        self.assertGreater(float(control["max_tilt_deg"]), 0)
        for axis in ("pid_x", "pid_y"):
            for k in ("kp", "ki", "kd"):
                self.assertGreaterEqual(float(control[axis][k]), 0.0)


class TestSmoothOutput(unittest.TestCase):
    """control.output_tau_s (low-pass) and control.max_rate_deg_s (slew-rate limit)."""

    def setUp(self):
        reset_pid()
        reset_output()
        self.cfg = make_config(kp=1.0, ki=0.0, kd=0.0)   # raw PID output saturates at once

    def test_without_settings_the_output_is_not_smoothed(self):
        pitch, roll = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        self.assertAlmostEqual(roll, 15.0)

    def test_rate_limit_bounds_each_step(self):
        self.cfg["control"]["max_rate_deg_s"] = 3.0
        prev = 0.0
        for _ in range(30):
            _, roll = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
            self.assertLessEqual(roll - prev, 3.0 * DT + 1e-9)
            prev = roll
        self.assertAlmostEqual(roll, 3.0, places=6)      # 1 s at 3 deg/s

    def test_low_pass_approaches_the_target_slowly(self):
        self.cfg["control"]["output_tau_s"] = 0.5
        _, first = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        self.assertGreater(first, 0.0)
        self.assertLess(first, 15.0 * 0.1)
        for _ in range(150):                              # 5 s = 10 tau
            _, roll = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        self.assertAlmostEqual(roll, 15.0, delta=0.01)

    def test_reset_pid_keeps_the_current_tilt(self):
        self.cfg["control"]["max_rate_deg_s"] = 3.0
        for _ in range(30):
            compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        reset_pid()                                       # new leg: no jump back to 0
        _, roll = compute_tilt((100, 100), (0, 0), (200, 100), DT, self.cfg)
        self.assertGreater(roll, 3.0 - 1e-9)

    def test_ease_to_level_and_reset_output(self):
        self.cfg["control"]["max_rate_deg_s"] = 3.0
        reset_output(pitch=-2.0, roll=1.0)
        pitch, roll = smooth_output(0.0, 0.0, DT, self.cfg)
        self.assertAlmostEqual(pitch, -2.0 + 3.0 * DT)
        self.assertAlmostEqual(roll, 1.0 - 3.0 * DT)
        reset_output()
        self.assertEqual(smooth_output(0.0, 0.0, DT, self.cfg), (0.0, 0.0))

    def test_min_tilt_kick(self):
        self.cfg = make_config(kp=0.001, ki=0.0, kd=0.0)
        self.cfg["control"].update(min_tilt_deg=1.5, deadband_px=10.0, stuck_speed_px_s=15.0)
        _, roll = compute_tilt((100, 100), (0, 0), (150, 100), DT, self.cfg)
        self.assertAlmostEqual(roll, 1.5)                        # stopped, 50 px away
        reset_output()
        pitch, _ = compute_tilt((100, 100), (0, 0), (100, 150), DT, self.cfg)
        self.assertAlmostEqual(pitch, -1.5)                      # +Y -> pitch < 0
        reset_output()
        _, roll = compute_tilt((100, 100), (0, 0), (105, 100), DT, self.cfg)
        self.assertLess(roll, 1.0)                               # inside the deadband
        reset_output()
        _, roll = compute_tilt((100, 100), (40, 0), (150, 100), DT, self.cfg)
        self.assertLess(roll, 1.0)                               # already rolling

    def test_output_never_exceeds_max_tilt(self):
        self.cfg["control"].update(max_tilt_deg=2.0, output_tau_s=0.1, max_rate_deg_s=50.0)
        for _ in range(60):
            pitch, roll = compute_tilt((100, 100), (0, 0), (600, 600), DT, self.cfg)
        self.assertAlmostEqual(roll, 2.0, places=5)
        self.assertAlmostEqual(pitch, -2.0, places=5)


if __name__ == "__main__":
    unittest.main()
