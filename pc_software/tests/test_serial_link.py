"""Hardware test: PC <-> Arduino link (docs/SPEC.md, section 3).

Needs only the Arduino connected by USB (servo power supply optional: with it
the board tilts slightly and you can watch the watchdog level it).

    cd pc_software
    python tests/test_serial_link.py                  # port from settings.yaml
    python tests/test_serial_link.py --port COM5 --seconds 5 --tilt-deg 2

Checks, using comms.serial_bridge.SerialBridge:
  1. Handshake: frames at 30 Hz for a few seconds; every frame gets its "K",
     the round trip fits in timeout_comm (50 ms) and the watchdog never fires.
  2. Watchdog: frames stop; the firmware must report "# watchdog" after
     WATCHDOG_TIMEOUT_MS (250 ms) plus the leveling ramp (10 x 20 ms).
  3. Bad frame: a malformed "<pitch,roll>" gets "E,..." and no "K".

Run with unittest it only checks the evaluation helpers (no hardware):
    python -m unittest tests.test_serial_link -v
"""
import argparse
import sys
import time
import unittest
from pathlib import Path

PC_SOFTWARE = Path(__file__).resolve().parent.parent
if str(PC_SOFTWARE) not in sys.path:
    sys.path.insert(0, str(PC_SOFTWARE))

from utils import load_config  # noqa: E402

FRAME_PERIOD_S = 1.0 / 30.0     # control loop rate (SPEC section 3)
BOOT_TIMEOUT_S = 4.0            # the UNO resets when the port is opened
READY_PREFIX = "# Stewart"      # first line printed by arduino_firmware.ino

# Must match arduino_firmware/settings.h
WATCHDOG_TIMEOUT_MS = 250
WATCHDOG_RAMP_MS = 10 * 20      # WATCHDOG_RAMP_STEPS x WATCHDOG_RAMP_MS
WATCHDOG_MARGIN_MS = 150        # USB latency + loop jitter
WATCHDOG_WAIT_S = 1.5           # give up waiting for the watchdog message after this

BAD_FRAME = b"<1,abc>\n"


# ----------------------------------------------------------------- evaluation helpers
def latency_stats(latencies_ms: list[float]) -> dict:
    """Mean / max / 95th percentile of the frame -> K round trips."""
    if not latencies_ms:
        return {"mean": 0.0, "max": 0.0, "p95": 0.0}
    ordered = sorted(latencies_ms)
    p95 = ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]
    return {"mean": sum(ordered) / len(ordered), "max": ordered[-1], "p95": p95}


def watchdog_delay_ok(delay_ms: float) -> bool:
    """The firmware prints its message after the timeout and the leveling ramp."""
    low = WATCHDOG_TIMEOUT_MS
    high = WATCHDOG_TIMEOUT_MS + WATCHDOG_RAMP_MS + WATCHDOG_MARGIN_MS
    return low <= delay_ms <= high


# ----------------------------------------------------------------- hardware run
class Report:
    def __init__(self):
        self.failures = 0

    def check(self, ok: bool, text: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
        if not ok:
            self.failures += 1


def wait_for_boot(bridge) -> bool:
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    while time.monotonic() < deadline:
        for line in bridge.poll_rx():
            print(f"  [Arduino] {line}")
            if line.startswith(READY_PREFIX):
                return True
        time.sleep(0.01)
    return False


def run_handshake(bridge, seconds: float, tilt_deg: float, timeout_s: float, report: Report) -> None:
    print(f"\n1) Handshake: frames at 30 Hz for {seconds:.0f} s (tilt +/-{tilt_deg} deg)")
    sent = acked = 0
    latencies, errors, watchdog_lines = [], [], []
    n_frames = int(seconds / FRAME_PERIOD_S)

    for i in range(n_frames):
        t_cycle = time.monotonic()
        # Alternate the sign every second so a powered platform visibly moves
        sign = 1 if (i // 30) % 2 == 0 else -1
        if not bridge.send_tilt(sign * tilt_deg, -sign * tilt_deg):
            continue
        sent += 1
        t_sent = time.monotonic()
        while time.monotonic() - t_sent < timeout_s:
            for line in bridge.poll_rx():
                if line.startswith("E,"):
                    errors.append(line)
                elif line.startswith("# watchdog"):
                    watchdog_lines.append(line)
            if not bridge.waiting_ack:
                acked += 1
                latencies.append((time.monotonic() - t_sent) * 1000.0)
                break
            time.sleep(0.0005)
        time.sleep(max(0.0, FRAME_PERIOD_S - (time.monotonic() - t_cycle)))

    stats = latency_stats(latencies)
    print(f"  frames sent={sent}  K received={acked}  "
          f"round trip mean={stats['mean']:.1f} ms  p95={stats['p95']:.1f} ms  max={stats['max']:.1f} ms")
    report.check(sent >= n_frames * 0.95, f"{sent}/{n_frames} frames sent (stop-and-wait did not stall)")
    report.check(acked == sent, f"one K per frame ({acked}/{sent})")
    report.check(acked > 0 and stats["max"] < timeout_s * 1000.0,
                 f"every K within timeout_comm ({stats['max']:.1f} < {timeout_s * 1000:.0f} ms)")
    report.check(not errors, "no E,... replies" + (f" (got {errors[:3]})" if errors else ""))
    report.check(not watchdog_lines, "watchdog did not fire while frames were arriving")


def run_watchdog(bridge, report: Report) -> None:
    print("\n2) Watchdog: stop sending frames")
    t_last = bridge.last_send_time  # time.monotonic() of the last frame
    delay_ms = None
    while time.monotonic() - t_last < WATCHDOG_WAIT_S:
        for line in bridge.poll_rx():
            if line.startswith("# watchdog"):
                delay_ms = (time.monotonic() - t_last) * 1000.0
                print(f"  [Arduino] {line}")
        if delay_ms is not None:
            break
        time.sleep(0.001)

    if delay_ms is None:
        report.check(False, f"no '# watchdog' message within {WATCHDOG_WAIT_S * 1000:.0f} ms")
        return
    high = WATCHDOG_TIMEOUT_MS + WATCHDOG_RAMP_MS + WATCHDOG_MARGIN_MS
    report.check(watchdog_delay_ok(delay_ms),
                 f"watchdog message after {delay_ms:.0f} ms (expected {WATCHDOG_TIMEOUT_MS}-{high} ms)")


def run_bad_frame(bridge, report: Report) -> None:
    print(f"\n3) Malformed frame {BAD_FRAME!r}")
    bridge.poll_rx()
    acks_before = bridge.acks_received
    bridge._port.write(BAD_FRAME)  # raw write on purpose: send_tilt() can't build a bad frame
    error_line = None
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline and error_line is None:
        for line in bridge.poll_rx():
            if line.startswith("E,"):
                error_line = line
        time.sleep(0.001)
    report.check(error_line is not None, f"Arduino replied with an error ({error_line})")
    report.check(bridge.acks_received == acks_before, "no K for the malformed frame")


def run_hardware(port: str, baud: int, timeout_comm_ms: float, units_per_deg: float,
                 seconds: float, tilt_deg: float) -> int:
    from comms.serial_bridge import SerialBridge

    report = Report()
    bridge = SerialBridge(port, baud, timeout_comm_ms, units_per_deg=units_per_deg)
    try:
        print(f"Port {port} open, waiting for the Arduino to boot...")
        report.check(wait_for_boot(bridge), "Arduino boot message received")
        run_handshake(bridge, seconds, tilt_deg, timeout_comm_ms / 1000.0, report)
        run_watchdog(bridge, report)
        run_bad_frame(bridge, report)
    finally:
        bridge.close()  # sends <0,0> and closes the port

    print("\nRESULT:", "ALL CHECKS PASSED" if report.failures == 0 else f"{report.failures} CHECK(S) FAILED")
    return 0 if report.failures == 0 else 1


# ----------------------------------------------------------------- unit tests (no hardware)
class TestEvaluationHelpers(unittest.TestCase):

    def test_latency_stats(self):
        stats = latency_stats([float(v) for v in range(1, 101)])
        self.assertAlmostEqual(stats["mean"], 50.5)
        self.assertEqual(stats["max"], 100.0)
        self.assertEqual(stats["p95"], 95.0)

    def test_latency_stats_empty(self):
        self.assertEqual(latency_stats([]), {"mean": 0.0, "max": 0.0, "p95": 0.0})

    def test_watchdog_window(self):
        self.assertFalse(watchdog_delay_ok(200))    # too early: frames were still valid
        self.assertTrue(watchdog_delay_ok(460))     # 250 ms + 200 ms ramp + USB
        self.assertFalse(watchdog_delay_ok(1000))   # too late


def main() -> int:
    serial_cfg = load_config().get("serial", {})
    parser = argparse.ArgumentParser(description="Hardware test of the PC <-> Arduino serial link.")
    parser.add_argument("--port", default=serial_cfg.get("port", "COM3"))
    parser.add_argument("--seconds", type=float, default=3.0, help="handshake duration (default 3 s)")
    parser.add_argument("--tilt-deg", type=float, default=2.0,
                        help="tilt sent during the handshake, in degrees (default 2)")
    args = parser.parse_args()
    return run_hardware(args.port, int(serial_cfg.get("baud_rate", 115200)),
                        float(serial_cfg.get("timeout_comm", 50)),
                        float(serial_cfg.get("units_per_deg", 10.0)),
                        args.seconds, args.tilt_deg)


if __name__ == "__main__":
    sys.exit(main())
