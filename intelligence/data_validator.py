import math


VALID_RANGES = {
    "roll": (-180, 180),
    "pitch": (-90, 90),
    "yaw": (-180, 180),
    "latitude": (-90, 90),
    "longitude": (-180, 180),
    "altitude": (-1000, 100000),
    "battery_voltage": (0, 60),
    "battery_remaining": (0, 100),
}


def _is_valid_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def check_data(data):
    result = {}

    for name, value in data.items():
        if value is None:
            result[name] = "MISSING"
        else:
            result[name] = "AVAILABLE"

    return result


def check_freshness(
    last_update,
    current_time,
    max_age=2.0,
    expected_messages=None,
):
    result = {}

    if not _is_valid_number(current_time):
        raise ValueError("current_time must be finite.")

    if not _is_valid_number(max_age) or max_age < 0:
        raise ValueError("max_age must be non-negative.")

    messages = (
        expected_messages
        if expected_messages is not None
        else last_update.keys()
    )

    for name in messages:

        if name not in last_update:
            result[name] = "MISSING"
            continue

        update_time = last_update[name]

        if not _is_valid_number(update_time):
            result[name] = "INVALID_TIME"
            continue

        age = current_time - update_time

        if age < 0:
            result[name] = "INVALID_TIME"

        elif age <= max_age:
            result[name] = "FRESH"

        else:
            result[name] = "STALE"

    return result


def check_validity(data):
    result = {}

    for name, value in data.items():

        if value is None:
            result[name] = "MISSING"
            continue

        if name not in VALID_RANGES:
            result[name] = "NOT_CHECKED"
            continue

        if not _is_valid_number(value):
            result[name] = "INVALID"
            continue

        minimum, maximum = VALID_RANGES[name]

        if minimum <= value <= maximum:
            result[name] = "VALID"
        else:
            result[name] = "INVALID"

    return result


def validate_data(
    data,
    last_update,
    current_time,
    max_age=2.0,
    expected_messages=None,
):
    return {
        "availability": check_data(data),
        "freshness": check_freshness(
            last_update,
            current_time,
            max_age,
            expected_messages,
        ),
        "validity": check_validity(data),
    }