"""UDP receiver for sensor packets and advisory return-path planning.

The receiver validates incoming JSON packets, assesses sensor readings and
prints a simulated return path when the mission controller requests retreat.
It does not send movement commands to any vehicle.
"""
import argparse
import json
import math
import socket
import threading
import time

from drone.gps_tracker import start_mavlink_gps
from intelligence.mission_controller import MissionController
from intelligence.sensor_packet import validate_sensor_packet
from intelligence.stream_processor import process_json_line


BUFFER_SIZE = 4096


def _is_finite_number(value):
    if isinstance(value, bool):
        return False

    if not isinstance(value, (int, float)):
        return False

    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def _translate_sensor_timestamps(packet, received_at):
    packet_timestamp = packet["timestamp"]
    sensor_timestamps = packet["sensor_timestamps"]

    translated = {}

    for name, sensor_timestamp in sensor_timestamps.items():
        if sensor_timestamp is None:
            translated[name] = None
            continue

        age = packet_timestamp - sensor_timestamp

        translated[name] = received_at - age

    return translated


def _packet_position(packet):
    """``(latitude, longitude)`` carried by the packet, or None.

    A position that is absent or malformed is ignored rather than fatal: the
    receiver falls back to the GPS fix, and a bad position field must not cost
    the operator the hazard assessment.
    """
    position = packet.get("position")

    if not isinstance(position, dict):
        return None

    latitude = position.get("latitude")
    longitude = position.get("longitude")

    if not _is_finite_number(latitude) or not _is_finite_number(longitude):
        return None

    if not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
        return None

    return (float(latitude), float(longitude))


def _assess_with_controller(
    controller,
    packet,
    position,
    link_ok,
):
    """Run one validated packet through the mission controller."""
    try:
        outcome = controller.update(
            sensor_data=packet["sensors"],
            last_update=packet["sensor_timestamps"],
            current_time=packet["timestamp"],
            position=position,
            link_ok=link_ok,
            cv_person_detected=packet.get("cv_person_detected", False),
            cv_confidence=packet.get("cv_confidence", 0.0),
        )

    except (ValueError, TypeError, OverflowError):
        return {
            "status": "INVALID_PACKET",
            "assessment": None,
            "retreat": None,
        }

    return {
        "status": "PROCESSED",
        "assessment": outcome["assessment"],
        "retreat": outcome["retreat"],
    }


def process_datagram(
    raw_data,
    address,
    last_sequences,
    controller=None,
    position=None,
    link_ok=True,
):
    """Decode, validate and assess one datagram.

    ``controller`` turns the receiver into the live mission path: the packet is
    recorded in the trail and a retreat can start. Without it the call reports
    an assessment only, which is the behaviour older callers rely on.
    """
    try:
        message = raw_data.decode("utf-8").strip()
        packet = json.loads(message)

    except (UnicodeDecodeError, json.JSONDecodeError):
        return {
            "status": "INVALID_JSON",
            "sequence": None,
            "assessment": None,
        }

    if not isinstance(packet, dict):
        return {
            "status": "INVALID_PACKET",
            "sequence": None,
            "assessment": None,
        }

    sequence = packet.get("sequence")

    if not validate_sensor_packet(packet):
        return {
            "status": "INVALID_PACKET",
            "sequence": sequence,
            "assessment": None,
        }

    sender_id = address[0]

    if sequence is not None:
        previous_sequence = last_sequences.get(sender_id)

        if (
            previous_sequence is not None
            and sequence <= previous_sequence
        ):
            return {
                "status": "DUPLICATE_OR_OUT_OF_ORDER_PACKET",
                "sequence": sequence,
                "last_accepted_sequence": previous_sequence,
                "assessment": None,
            }

    received_at = time.monotonic()

    processed_packet = dict(packet)
    processed_packet["timestamp"] = received_at

    try:
        processed_packet["sensor_timestamps"] = (
            _translate_sensor_timestamps(
                packet,
                received_at,
            )
        )

        if controller is None:
            processed_message = json.dumps(
                processed_packet,
                allow_nan=False,
            )

            result = process_json_line(processed_message)
        else:
            current_position = _packet_position(packet)

            if current_position is None:
                current_position = position

            result = _assess_with_controller(
                controller,
                processed_packet,
                current_position,
                link_ok,
            )

    except (ValueError, TypeError, OverflowError):
        return {
            "status": "INVALID_PACKET",
            "sequence": sequence,
            "assessment": None,
        }

    if not isinstance(result, dict):
        return {
            "status": "PROCESSING_ERROR",
            "sequence": sequence,
            "assessment": None,
        }

    if (
        sequence is not None
        and result.get("status") == "PROCESSED"
    ):
        last_sequences[sender_id] = sequence

    result["sequence"] = sequence

    return result


def _print_retreat(retreat):
    """One readable line while a retreat is under way, or nothing."""
    if not retreat or not retreat.get("active"):
        return

    line = (
        f"RETREAT ({retreat['reason']}): "
        f"{retreat['remaining_waypoints']} waypoints left"
    )

    leg = retreat.get("next_leg")

    if leg is None:
        line += ", no position known so no waypoint yet"
    else:
        line += (
            f", next leg {leg['distance_m']:.1f} m "
            f"at {leg['bearing_deg']:.1f} deg"
        )

    print(line, flush=True)


def main():
    """Run a UDP receiver that reports assessments and simulated return paths.

    This entry point never sends movement commands to a drone or rover.
    It can use packet-provided positions or read-only MAVLink GPS telemetry.
    """
    parser = argparse.ArgumentParser(
        description="UDP Sensor Intelligence Receiver (advisory/simulation only)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="IP address to listen on")
    parser.add_argument("--port", type=int, default=5005, help="UDP port to listen on")
    parser.add_argument(
        "--model", choices=("v1", "v2"), default="v1",
        help="Priority model to use (default: v1)",
    )
    parser.add_argument(
        "--gps", default=None, metavar="CONNECTION",
        help="Optional read-only MAVLink GPS telemetry connection",
    )
    parser.add_argument(
        "--link-timeout", type=float, default=5.0, metavar="SECONDS",
        help="Mark the telemetry link stale after this many seconds without a fix",
    )
    parser.add_argument(
        "--no-retreat", action="store_true",
        help="Report assessments only; do not plan a return path",
    )
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535.")
    if not math.isfinite(args.link_timeout) or args.link_timeout <= 0:
        parser.error("Link timeout must be a positive number of seconds.")

    controller = None if args.no_retreat else MissionController(model=args.model)
    gps = None
    gps_thread = None
    gps_stop = threading.Event()

    if args.gps is not None:
        try:
            gps, gps_thread = start_mavlink_gps(
                args.gps,
                stop_event=gps_stop,
            )
        except (RuntimeError, OSError, ValueError) as error:
            print(f"GPS telemetry unavailable: {error}", flush=True)

    last_sequences = {}
    print("UDP Sensor Intelligence Receiver", flush=True)
    print("Mode: advisory/simulation only; no vehicle movement commands are sent.", flush=True)

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind((args.host, args.port))
            print(f"Listening on {args.host}:{args.port}", flush=True)
            print("Press Ctrl+C to stop.\n", flush=True)

            while True:
                raw_data, address = server.recvfrom(BUFFER_SIZE)
                position = gps.position() if gps is not None else None
                link_ok = (
                    gps.link_ok(max_age=args.link_timeout)
                    if gps is not None else True
                )
                result = process_datagram(
                    raw_data,
                    address,
                    last_sequences,
                    controller=controller,
                    position=position,
                    link_ok=link_ok,
                )
                print(f"\nPacket received from {address}", flush=True)
                print(json.dumps(result, indent=2, allow_nan=False), flush=True)
                _print_retreat(result.get("retreat"))
    except KeyboardInterrupt:
        print("\nUDP receiver stopped.", flush=True)
    except OSError as error:
        print(f"Receiver error: {error}", flush=True)
    finally:
        gps_stop.set()
        if gps_thread is not None:
            gps_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
