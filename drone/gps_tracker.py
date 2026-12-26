"""Newest drone GPS fix, shared between telemetry and the mission layer.

The mission layer needs one thing from the drone: where it is. This module
holds that fix behind a lock and can fill it from a MAVLink link in a
background thread, so the packet loop never waits on telemetry.

Importing this module does not import pymavlink and does not open a socket.
``start_mavlink_gps`` does both, and only when it is called.
"""

import math
import threading
import time

from drone.drone_status import parse_global_position

GPS_MESSAGE = "GLOBAL_POSITION_INT"
POSITION_MESSAGE_ID = 33
POSITION_INTERVAL_US = 200_000
POSITION_RATE_HZ = 5
REQUEST_EVERY_S = 2.0
MAX_REQUESTS = 10


def _is_finite_number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


class GpsTracker:
    """Holds the newest position and the time it arrived."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._latitude = None
        self._longitude = None
        self._fix_time = None

    def update(self, latitude, longitude, now=None):
        """Store one fix. Returns False when the values are not a position."""
        if (
            not _is_finite_number(latitude)
            or not _is_finite_number(longitude)
            or not -90.0 <= latitude <= 90.0
            or not -180.0 <= longitude <= 180.0
        ):
            return False

        if now is not None and not _is_finite_number(now):
            raise ValueError("now must be a finite number.")

        with self._lock:
            self._latitude = float(latitude)
            self._longitude = float(longitude)
            self._fix_time = self._clock() if now is None else float(now)

        return True

    def position(self):
        """``(latitude, longitude)`` of the newest fix, or None before one."""
        with self._lock:
            if self._latitude is None:
                return None

            return (self._latitude, self._longitude)

    def fix_age(self, now=None):
        """Seconds since the newest fix, or None when there has been none."""
        with self._lock:
            fix_time = self._fix_time

        if fix_time is None:
            return None

        current = self._clock() if now is None else float(now)

        return max(0.0, current - fix_time)

    def link_ok(self, max_age=2.0, now=None):
        """False only when a fix existed and has since gone stale.

        Before the first fix there is no evidence that the link was lost, so
        this reports True and the trail simply has no points yet.
        """
        age = self.fix_age(now)

        if age is None:
            return True

        return age <= max_age


def request_position_stream(connection):
    """Ask the link for ``GLOBAL_POSITION_INT`` at 5 Hz.

    An autopilot or a simulator sends only heartbeats on a new link until
    something asks for more. Mission Planner asks on its own link, so a second
    link sees no position without this call. Target 0 is broadcast, which also
    works before the first heartbeat tells us the system id.
    """
    from pymavlink import mavutil

    mav = connection.mav

    mav.command_long_send(
        0,
        0,
        mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
        0,
        POSITION_MESSAGE_ID,
        POSITION_INTERVAL_US,
        0,
        0,
        0,
        0,
        0,
    )

    mav.request_data_stream_send(
        0,
        0,
        mavutil.mavlink.MAV_DATA_STREAM_POSITION,
        POSITION_RATE_HZ,
        1,
    )


def follow_mavlink(
    tracker,
    connection,
    stop_event=None,
    timeout=1.0,
    request_stream=False,
):
    """Copy every ``GLOBAL_POSITION_INT`` fix into ``tracker`` until stopped."""
    stop_event = stop_event if stop_event is not None else threading.Event()
    requests = 0
    next_request = 0.0

    try:
        while not stop_event.is_set():
            if (
                request_stream
                and requests < MAX_REQUESTS
                and tracker.position() is None
                and time.monotonic() >= next_request
            ):
                # Ask again until the first fix arrives: the link may come up
                # before the autopilot finishes booting. A link that refuses
                # the request must not stop the read loop.
                try:
                    request_position_stream(connection)
                except (OSError, ValueError, AttributeError):
                    pass

                requests += 1
                next_request = time.monotonic() + REQUEST_EVERY_S

            message = connection.recv_match(
                type=GPS_MESSAGE,
                blocking=True,
                timeout=timeout,
            )

            if message is None:
                continue

            parsed = parse_global_position(message)

            if parsed is not None:
                tracker.update(parsed["latitude"], parsed["longitude"])

    except (OSError, ValueError):
        # A broken link must not take the mission down. The tracker keeps the
        # last fix, and ``link_ok`` turns that into a stale-link report.
        pass

    finally:
        connection.close()


def start_mavlink_gps(
    connection_string,
    tracker=None,
    stop_event=None,
    on_connection=None,
):
    """Open a MAVLink link and keep ``tracker`` at its newest fix.

    Returns ``(tracker, thread)``. The thread is a daemon, so it cannot keep
    the process alive on its own.

    ``on_connection`` receives the open link before the read thread starts, so
    a caller that also sends commands can share the one link instead of opening
    a second one.
    """
    try:
        from pymavlink import mavutil
    except ImportError as error:
        raise RuntimeError(
            "pymavlink is not installed. Run: pip install -r requirements.txt"
        ) from error

    tracker = tracker if tracker is not None else GpsTracker()
    stop_event = stop_event if stop_event is not None else threading.Event()

    connection = mavutil.mavlink_connection(connection_string)

    if on_connection is not None:
        on_connection(connection)

    thread = threading.Thread(
        target=follow_mavlink,
        args=(tracker, connection, stop_event),
        kwargs={"request_stream": True},
        name="mavlink-gps",
        daemon=True,
    )
    thread.start()

    return tracker, thread
