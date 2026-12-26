import time

from pymavlink import mavutil

from drone.drone_status import (
    parse_attitude,
    parse_global_position,
    parse_sys_status,
)
from intelligence.data_validator import validate_data


# Configuration
MAX_AGE = 2.0

EXPECTED_MESSAGES = [
    "ATTITUDE",
    "GLOBAL_POSITION_INT",
    "SYS_STATUS"
]

CONNECTION_STRING = "udpin:127.0.0.1:14551"


def main():

    connection = mavutil.mavlink_connection(
        CONNECTION_STRING
    )

    print("Waiting for heartbeat...")

    try:
        heartbeat = connection.wait_heartbeat(timeout=30)

        if heartbeat is None:
            raise TimeoutError(
                "No heartbeat received within 30 seconds."
            )

        print("Connected!")

        # Latest drone telemetry values
        drone_data = {
            "roll": None,
            "pitch": None,
            "yaw": None,
            "latitude": None,
            "longitude": None,
            "altitude": None,
            "battery_voltage": None,
            "battery_remaining": None
        }

        # Last reception time for each MAVLink message
        last_update = {}

        while True:

            message = connection.recv_match(
                type=EXPECTED_MESSAGES,
                blocking=True,
                timeout=1
            )

            now = time.monotonic()

            if message is not None:

                message_type = message.get_type()

                # The parsers live in drone_status so the one-shot and
                # streaming paths cannot disagree about a field again.
                if message_type == "ATTITUDE":
                    drone_data.update(parse_attitude(message))

                elif message_type == "GLOBAL_POSITION_INT":
                    drone_data.update(parse_global_position(message))

                elif message_type == "SYS_STATUS":
                    # Keep the last known value when a field is unknown.
                    parsed = parse_sys_status(message)

                    for name, value in parsed.items():
                        if value is not None:
                            drone_data[name] = value

                # Record message reception time
                last_update[message_type] = now

            # Validate telemetry and message freshness
            validation_result = validate_data(
                drone_data,
                last_update,
                now,
                max_age=MAX_AGE,
                expected_messages=EXPECTED_MESSAGES
            )

            data_quality = validation_result["freshness"]

            print("\n--- VALIDATOR OUTPUT ---")
            print(validation_result)

            print("\n--- DRONE STATUS ---")

            for key, value in drone_data.items():
                print(key, ":", value)

            print("\n--- DATA QUALITY ---")

            for message_name in EXPECTED_MESSAGES:

                status = data_quality[message_name]

                if message_name in last_update:

                    age = now - last_update[message_name]

                    print(
                        message_name,
                        ":",
                        status,
                        "| Reception age:",
                        round(age, 2),
                        "seconds"
                    )

                else:
                    print(message_name, ":", status)

    except KeyboardInterrupt:
        print("\nTelemetry stopped by user.")

    finally:
        connection.close()
        print("Connection closed.")


if __name__ == "__main__":
    main()