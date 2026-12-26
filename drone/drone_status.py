"""Read attitude, position and battery telemetry from a MAVLink link.

Importing this module does nothing; running it opens the telemetry link and
prints one snapshot. Each message is parsed by a pure function so the parsing
can be tested without a vehicle or a socket.
"""

import math
import sys

try:
    from pymavlink import mavutil
except ImportError:  # pragma: no cover - depends on the machine
    mavutil = None


CONNECTION_STRING = "udpin:127.0.0.1:14551"
REQUEST_TIMEOUT_S = 10.0

GPS_SCALE = 10_000_000.0   # GLOBAL_POSITION_INT lat/lon are scaled integers
MILLIMETRES_PER_METRE = 1000.0

# MAVLink sentinels, not measurements. See drone.battery for the same values.
UNKNOWN_BATTERY_REMAINING = -1
UNKNOWN_VOLTAGE_BATTERY = 0
UINT16_MAX = 65535


def parse_attitude(message):
    """Roll, pitch and yaw in degrees, or ``None`` if the message is missing."""
    if message is None:
        return None

    return {
        "roll": round(math.degrees(message.roll), 2),
        "pitch": round(math.degrees(message.pitch), 2),
        "yaw": round(math.degrees(message.yaw), 2),
    }


def parse_global_position(message):
    """Latitude, longitude and relative altitude, or ``None`` if missing."""
    if message is None:
        return None

    return {
        "latitude": message.lat / GPS_SCALE,
        "longitude": message.lon / GPS_SCALE,
        "altitude": message.relative_alt / MILLIMETRES_PER_METRE,
    }


def parse_sys_status(message):
    """Battery voltage and remaining charge, or ``None`` if the message is missing."""
    if message is None:
        return None

    raw_voltage = getattr(
        message,
        "voltage_battery",
        UNKNOWN_VOLTAGE_BATTERY,
    )
    raw_remaining = getattr(
        message,
        "battery_remaining",
        UNKNOWN_BATTERY_REMAINING,
    )

    voltage = None

    if raw_voltage not in (UNKNOWN_VOLTAGE_BATTERY, UINT16_MAX):
        voltage = raw_voltage / 1000.0

    remaining = None

    if raw_remaining != UNKNOWN_BATTERY_REMAINING:
        remaining = raw_remaining

    return {
        "battery_voltage": voltage,
        "battery_remaining": remaining,
    }


def read_drone_status(connection, timeout=REQUEST_TIMEOUT_S):
    """Collect one snapshot, skipping any message that does not arrive."""
    status = {}

    for message_type, parser in (
        ("ATTITUDE", parse_attitude),
        ("GLOBAL_POSITION_INT", parse_global_position),
        ("SYS_STATUS", parse_sys_status),
    ):
        message = connection.recv_match(
            type=message_type,
            blocking=True,
            timeout=timeout,
        )
        parsed = parser(message)

        if parsed is not None:
            status.update(parsed)

    return status


def main():
    if mavutil is None:
        raise SystemExit(
            "pymavlink is not installed. Run: pip install -r requirements.txt"
        )

    connection = mavutil.mavlink_connection(CONNECTION_STRING)

    print("Waiting for heartbeat...")
    connection.wait_heartbeat()
    print("Connected!")

    drone_data = read_drone_status(connection)

    print("\nDrone Status")
    print(drone_data)

    return 0


if __name__ == "__main__":
    sys.exit(main())
