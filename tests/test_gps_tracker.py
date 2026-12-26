import threading
import unittest
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from drone.gps_tracker import GpsTracker, follow_mavlink


class FakePositionMessage:
    """The fields ``parse_global_position`` reads, as MAVLink sends them."""

    lat = 129_692_000
    lon = 791_559_000
    relative_alt = 0


class FakeMav:
    """Records the stream requests the read loop sends."""

    def __init__(self):
        self.commands = []
        self.stream_requests = []

    def command_long_send(self, *args):
        self.commands.append(args)

    def request_data_stream_send(self, *args):
        self.stream_requests.append(args)


class OneFixConnection:
    """Returns one message, then asks the read loop to stop."""

    def __init__(self, message, stop_event):
        self.message = message
        self.stop_event = stop_event
        self.calls = 0
        self.closed = False
        self.mav = FakeMav()

    def recv_match(self, type=None, blocking=True, timeout=1.0):
        self.calls += 1

        if self.calls == 1:
            return self.message

        self.stop_event.set()
        return None

    def close(self):
        self.closed = True


class TestGpsTracker(unittest.TestCase):

    def test_no_fix_yet(self):
        tracker = GpsTracker()

        self.assertIsNone(tracker.position())
        self.assertIsNone(tracker.fix_age())
        self.assertTrue(tracker.link_ok())

    def test_update_stores_the_position(self):
        tracker = GpsTracker()

        self.assertTrue(tracker.update(12.9692, 79.1559, now=100.0))

        self.assertEqual(tracker.position(), (12.9692, 79.1559))
        self.assertEqual(tracker.fix_age(now=100.0), 0.0)
        self.assertTrue(tracker.link_ok(max_age=2.0, now=102.0))

    def test_a_stale_fix_is_a_lost_link(self):
        tracker = GpsTracker()
        tracker.update(12.9692, 79.1559, now=100.0)

        self.assertFalse(tracker.link_ok(max_age=2.0, now=103.0))

    def test_values_that_are_not_a_position_are_rejected(self):
        tracker = GpsTracker()

        self.assertFalse(tracker.update(None, 79.1559))
        self.assertFalse(tracker.update(91.0, 79.1559))
        self.assertFalse(tracker.update(12.9692, 181.0))
        self.assertFalse(tracker.update("north", 79.1559))

        self.assertIsNone(tracker.position())

    def test_follow_mavlink_copies_a_fix(self):
        tracker = GpsTracker()
        stop_event = threading.Event()
        connection = OneFixConnection(FakePositionMessage(), stop_event)

        follow_mavlink(tracker, connection, stop_event)

        self.assertEqual(tracker.position(), (12.9692, 79.1559))
        self.assertTrue(connection.closed)
        self.assertEqual(connection.mav.commands, [])

    def test_follow_mavlink_asks_for_the_position_stream(self):
        # Stub only the two MAVLink enum values used by this function. The unit
        # test validates our request construction without requiring a live
        # autopilot or the optional pymavlink package in the test environment.
        pymavlink_module = ModuleType("pymavlink")
        pymavlink_module.mavutil = SimpleNamespace(
            mavlink=SimpleNamespace(
                MAV_CMD_SET_MESSAGE_INTERVAL=511,
                MAV_DATA_STREAM_POSITION=6,
            )
        )

        tracker = GpsTracker()
        stop_event = threading.Event()
        connection = OneFixConnection(FakePositionMessage(), stop_event)

        with patch.dict(sys.modules, {"pymavlink": pymavlink_module}):
            follow_mavlink(
                tracker,
                connection,
                stop_event,
                request_stream=True,
            )

        self.assertEqual(len(connection.mav.commands), 1)
        self.assertEqual(len(connection.mav.stream_requests), 1)
        self.assertEqual(connection.mav.commands[0][2], 511)
        self.assertEqual(connection.mav.commands[0][4], 33)
        self.assertEqual(connection.mav.commands[0][5], 200_000)
        self.assertEqual(connection.mav.stream_requests[0][2], 6)
        self.assertEqual(connection.mav.stream_requests[0][3], 5)
        self.assertEqual(tracker.position(), (12.9692, 79.1559))


if __name__ == "__main__":
    unittest.main(verbosity=2)
