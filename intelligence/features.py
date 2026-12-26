"""Feature extraction for the priority model (v2 schema).

Shared by the training script and, once it is agreed, the live pipeline.
Nothing here loads a model or makes a decision; it only turns readings into the
numeric vector that training and inference must agree on.

Why the trends exist: a single reading cannot tell a rescue operator whether a
gas reading of 290 is background noise or a fire building up. The rate of
change can, and the rule ladder cannot see it.
"""

import math
from collections import deque


FEATURE_NAMES = (
    "gas_level",
    "temperature",
    "distance",
    "gas_slope",
    "temperature_slope",
    "distance_closing_rate",
    "sensors_valid",
    "sensors_missing",
    "sensors_stale",
    "obstacle_detected",
    "hazard_detected",
    "cv_person_detected",
    "cv_confidence",
    "cv_present",
    "cv_age_seconds",
)

TREND_SENSORS = ("gas_level", "temperature", "distance")

DEFAULT_WINDOW = 5

# Two readings closer together than this cannot support a meaningful rate, so
# the slope is reported as unknown instead of amplified noise.
MIN_TREND_SPAN_S = 0.25

# An age only means something for a timestamped detection that exists, so
# ``cv_age_seconds`` reports None rather than a sentinel number. A sentinel is a
# value the tree can split on, which quietly turns one feature into a second copy
# of the detection flag and attributes its importance to the wrong column. None
# cannot be split on, so the vector carries an explicit ``cv_present`` flag and
# the age column stays neutral when there is nothing to age.

# A reading that did not qualify as usable is reported as 0, matching the value
# the previous model was trained with. It is a sentinel, not a measurement.
UNAVAILABLE_READING = 0.0


def _is_finite(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


class SensorTrendTracker:
    """Keeps a short per-sensor history and reports rates of change."""

    def __init__(
        self,
        window=DEFAULT_WINDOW,
        min_span_s=MIN_TREND_SPAN_S,
    ):
        if (
            isinstance(window, bool)
            or not isinstance(window, int)
            or window < 2
        ):
            raise ValueError("window must be an integer of at least 2.")

        if (
            isinstance(min_span_s, bool)
            or not isinstance(min_span_s, (int, float))
            or not math.isfinite(min_span_s)
            or min_span_s < 0
        ):
            raise ValueError(
                "min_span_s must be a finite non-negative number."
            )

        self.window = window
        self.min_span_s = float(min_span_s)
        self._samples = {
            name: deque(maxlen=window) for name in TREND_SENSORS
        }

    def add(self, sensor, value, timestamp):
        """Record one reading. Returns False when it was ignored."""
        if sensor not in self._samples:
            raise ValueError(f"Unknown sensor: {sensor}")

        if value is None:
            return False

        if not _is_finite(value) or not _is_finite(timestamp):
            raise ValueError(
                "value and timestamp must be finite numbers."
            )

        buffer = self._samples[sensor]

        # Keep the buffer oldest-first; a repeated or out-of-order timestamp
        # would make the span negative or zero.
        if buffer and timestamp <= buffer[-1][0]:
            return False

        buffer.append((float(timestamp), float(value)))

        return True

    def rate(self, sensor):
        """Change per second across the window, or None without history."""
        if sensor not in self._samples:
            raise ValueError(f"Unknown sensor: {sensor}")

        buffer = self._samples[sensor]

        if len(buffer) < 2:
            return None

        first_time, first_value = buffer[0]
        last_time, last_value = buffer[-1]
        span = last_time - first_time

        if span < self.min_span_s:
            return None

        return (last_value - first_value) / span

    def sample_counts(self):
        return {
            name: len(buffer) for name, buffer in self._samples.items()
        }

    def reset(self):
        for buffer in self._samples.values():
            buffer.clear()


def cv_age_seconds(cv_person_detected, cv_timestamp=None, now=None):
    """How long ago the person detection was made, or None when it has no age.

    None means "no age to report": either nothing was detected, or the
    detection arrived without a timestamp so there is nothing to age it against.
    Report it as 0.0 and a fresh detection becomes indistinguishable from a
    stale one that was never timed.
    """
    if not cv_person_detected or cv_timestamp is None:
        return None

    if now is None or not _is_finite(now) or not _is_finite(cv_timestamp):
        raise ValueError(
            "now and cv_timestamp must be finite numbers."
        )

    return max(0.0, float(now) - float(cv_timestamp))


def build_features(snapshot, tracker, now=None):
    """Turn one validated snapshot into the 15-feature vector.

    ``snapshot`` carries what the pipeline already knows: ``usable`` readings,
    the per-sensor quality counts, the hazard/obstacle flags and the CV
    observation. Missing keys fall back to their neutral sentinel.
    """
    if not isinstance(snapshot, dict):
        raise ValueError("snapshot must be a dictionary.")

    usable = snapshot.get("usable") or {}

    if not isinstance(usable, dict):
        raise ValueError("usable must be a dictionary.")

    for name in ("sensors_valid", "sensors_missing", "sensors_stale"):
        value = snapshot.get(name, 0)

        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{name} must be a non-negative integer."
            )

    gas_slope = tracker.rate("gas_level")
    temperature_slope = tracker.rate("temperature")
    distance_rate = tracker.rate("distance")

    cv_person_detected = bool(
        snapshot.get("cv_person_detected", False)
    )
    cv_confidence = snapshot.get("cv_confidence", 0.0)

    age = cv_age_seconds(
        cv_person_detected,
        snapshot.get("cv_timestamp"),
        now,
    )

    if not _is_finite(cv_confidence) or not 0.0 <= cv_confidence <= 1.0:
        raise ValueError("cv_confidence must be between 0 and 1.")

    return {
        "gas_level": float(
            usable.get("gas_level", UNAVAILABLE_READING)
        ),
        "temperature": float(
            usable.get("temperature", UNAVAILABLE_READING)
        ),
        "distance": float(
            usable.get("distance", UNAVAILABLE_READING)
        ),
        "gas_slope": 0.0 if gas_slope is None else float(gas_slope),
        "temperature_slope": (
            0.0
            if temperature_slope is None
            else float(temperature_slope)
        ),
        # Positive means the robot is getting closer to whatever is ahead.
        "distance_closing_rate": (
            0.0 if distance_rate is None else -float(distance_rate)
        ),
        "sensors_valid": int(snapshot.get("sensors_valid", 0)),
        "sensors_missing": int(snapshot.get("sensors_missing", 0)),
        "sensors_stale": int(snapshot.get("sensors_stale", 0)),
        "obstacle_detected": int(bool(snapshot.get("obstacle_detected", False))),
        "hazard_detected": int(bool(snapshot.get("hazard_detected", False))),
        "cv_person_detected": int(cv_person_detected),
        "cv_confidence": float(cv_confidence),
        "cv_present": 0 if age is None else 1,
        "cv_age_seconds": 0.0 if age is None else float(age),
    }
