"""Unit tests for solver/comms/serial_bridge.py (docs/architecture.md, sections 3 and 6).

Run from the repository root:
    python -m unittest tests.test_serial_bridge -v

No Arduino needed: serial.Serial is replaced by a fake port and the clock is
controlled by the test.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import serial

SOLVER_DIR = Path(__file__).resolve().parents[1]
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from solver.comms import serial_bridge  # noqa: E402
from solver.comms import SerialBridge  # noqa: E402
from solver.utils import load_config  # noqa: E402


class FakeSerial:
    """Minimal stand-in for serial.Serial: records writes, serves queued RX bytes."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.written = []
        self.rx = b""
        self.is_open = True
        self.fail_next_write = False

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, n):
        data, self.rx = self.rx[:n], self.rx[n:]
        return data

    def write(self, data):
        if self.fail_next_write:
            self.fail_next_write = False
            raise serial.SerialTimeoutException("write timeout")
        self.written.append(data)
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.is_open = False

    # helper for tests: what the Arduino "answers"
    def feed(self, data: bytes):
        self.rx += data


class BridgeTestCase(unittest.TestCase):

    def setUp(self):
        self.now = 100.0
        patch_serial = mock.patch.object(serial_bridge.serial, "Serial", FakeSerial)
        patch_time = mock.patch.object(serial_bridge.time, "monotonic", lambda: self.now)
        patch_serial.start()
        patch_time.start()
        self.addCleanup(patch_serial.stop)
        self.addCleanup(patch_time.stop)
        self.bridge = SerialBridge("COM_TEST", 115200, 50.0, units_per_deg=10.0)
        self.port = self.bridge._port


class TestOpen(BridgeTestCase):

    def test_port_opened_non_blocking_8n1_no_flow_control(self):
        kw = self.port.kwargs
        self.assertEqual(kw["port"], "COM_TEST")
        self.assertEqual(kw["baudrate"], 115200)
        self.assertEqual(kw["timeout"], 0)
        self.assertFalse(kw["rtscts"])

    def test_units_per_deg_must_be_positive(self):
        with self.assertRaises(ValueError):
            SerialBridge("COM_TEST", units_per_deg=0)


class TestFrameFormat(BridgeTestCase):

    def test_degrees_converted_to_integer_units(self):
        self.assertTrue(self.bridge.send_tilt(4.25, -1.8))
        self.assertEqual(self.port.written[-1], b"<-42,-18>\n")

    def test_per_axis_units_per_deg(self):
        # measured: 90 units = 9 deg in pitch (10 units/deg), 12.5 deg in roll (7.2 units/deg)
        bridge = SerialBridge("COM_TEST", units_per_deg=8.6, units_per_deg_pitch=10.0,
                              units_per_deg_roll=7.2)
        bridge.send_tilt(2.0, -2.0)
        self.assertEqual(bridge._port.written[-1], b"<-20,-14>\n")

    def test_level_frame(self):
        self.bridge.send_tilt(0.0, 0.0)
        self.assertEqual(self.port.written[-1], b"<0,0>\n")

    def test_units_clamped_to_firmware_range(self):
        self.bridge.send_tilt(15.0, -15.0)   # 150 units -> 90
        self.assertEqual(self.port.written[-1], b"<-90,-90>\n")

    def test_order_is_pitch_then_roll(self):
        # pitch is also flipped: the firmware uses the opposite sign
        self.bridge.send_tilt(1.0, 2.0)
        self.assertEqual(self.port.written[-1], b"<-10,20>\n")
        self.assertEqual(self.bridge.last_units, (-10, 20))


class TestStopAndWait(BridgeTestCase):

    def test_second_frame_waits_for_ack(self):
        self.assertTrue(self.bridge.send_tilt(1, 1))
        self.now += 0.010
        self.assertFalse(self.bridge.send_tilt(2, 2))
        self.assertEqual(len(self.port.written), 1)

    def test_ack_unlocks_next_frame(self):
        self.bridge.send_tilt(1, 1)
        self.port.feed(b"K\n")
        self.now += 0.010
        self.assertTrue(self.bridge.send_tilt(2, 2))
        self.assertEqual(self.port.written[-1], b"<-20,20>\n")
        self.assertEqual(self.bridge.acks_received, 1)
        self.assertEqual(self.bridge.timeouts, 0)

    def test_timeout_comm_unlocks_without_ack(self):
        self.bridge.send_tilt(1, 1)
        self.now += 0.049
        self.assertFalse(self.bridge.send_tilt(2, 2))
        self.now += 0.002   # 51 ms after the first frame
        self.assertTrue(self.bridge.send_tilt(2, 2))
        self.assertEqual(self.bridge.timeouts, 1)

    def test_write_timeout_does_not_crash_or_block(self):
        self.port.fail_next_write = True
        self.assertFalse(self.bridge.send_tilt(1, 1))
        self.assertFalse(self.bridge.waiting_ack)
        self.assertTrue(self.bridge.send_tilt(1, 1))


class TestReceive(BridgeTestCase):

    def test_lines_split_across_reads(self):
        self.port.feed(b"# Stewart li")
        self.assertEqual(self.bridge.poll_rx(), [])
        self.port.feed(b"sta\r\nK\n")
        self.assertEqual(self.bridge.poll_rx(), ["# Stewart lista", "K"])

    def test_btn_start_and_errors_are_returned(self):
        self.port.feed(b"BTN_START\nE,formato <pitch,roll>\n")
        self.assertEqual(self.bridge.poll_rx(), ["BTN_START", "E,formato <pitch,roll>"])
        self.assertEqual(self.bridge.acks_received, 0)

    def test_crlf_ack_from_println(self):
        # Arduino Serial.println sends "K\r\n"
        self.bridge.send_tilt(1, 1)
        self.port.feed(b"K\r\n")
        self.bridge.poll_rx()
        self.assertFalse(self.bridge.waiting_ack)

    def test_poll_without_data_returns_empty(self):
        self.assertEqual(self.bridge.poll_rx(), [])


class TestClose(BridgeTestCase):

    def test_close_levels_board_and_closes(self):
        self.bridge.close()
        self.assertEqual(self.port.written[-1], b"<0,0>\n")
        self.assertFalse(self.port.is_open)

    def test_close_twice_is_safe(self):
        self.bridge.close()
        self.bridge.close()
        self.assertEqual(self.port.written.count(b"<0,0>\n"), 1)


class TestSettingsYaml(unittest.TestCase):

    def test_serial_section_has_bridge_keys(self):
        s = load_config()["serial"]
        self.assertIsInstance(s["port"], str)
        self.assertEqual(int(s["baud_rate"]), 115200)
        self.assertGreater(float(s["timeout_comm"]), 0)
        self.assertGreater(float(s["units_per_deg"]), 0)


if __name__ == "__main__":
    unittest.main()
