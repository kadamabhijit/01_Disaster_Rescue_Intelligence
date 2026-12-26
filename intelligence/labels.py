"""The label an operator would give, used to build training data.

``intelligence.rules`` answers from the latest reading alone. That makes it a
reasonable safety floor and a poor teaching signal: it calls a gas reading of
290 that is climbing 85 units every second LOW, and a model trained on those
answers learns that every trend feature is noise. It scored gas slope and
temperature slope 0.000 importance for exactly that reason.

This module adds the one thing a single reading cannot say -- direction and
speed -- and the trainer labels with the result. It is a labelling policy, not a
live decision: the pipeline still takes the learned model's answer, with the rule
ladder kept only as the floor. Keeping the escalation here means one place
decides what "worse than the reading says" is, every authored scenario can be
checked against it, and every disagreement is still printable next to the rule
answer.

A trend only counts when the reading is close enough to its own threshold for
the trend to matter: a fire will not reach a gas alarm from 100 counts in the
second it takes to react.
"""

from intelligence.rules import (
    PRIORITY_LEVELS,
    SEVERITY,
    SEVERE_TEMPERATURE,
    rule_priority,
)
from intelligence.sensor_fusion import DEFAULT_THRESHOLDS

# A climb is only alarming while the reading is still short of the threshold.
GAS_CLIMB_RATE = 40.0          # counts per second
GAS_APPROACH_FRACTION = 0.6    # ...and already inside 60% of the gas threshold

TEMPERATURE_CLIMB_RATE = 4.0   # degrees per second
TEMPERATURE_APPROACH_STEP = 12.0  # ...and within 12 C of the severe cut-off

CLOSING_DISTANCE_RATE = 10.0   # cm per second
CLOSING_RANGE_CM = 200.0       # ...with at least this much room to react

# One level is the whole escalation. A single trend is a warning, not a reason to
# jump from a quiet room to HIGH.
ESCALATION_STEPS = 1

# Share of bulk scenes whose readings start inside the approach band, so the
# model sees trends and their steady counterparts at the same levels instead of
# only at random points across the range.
APPROACH_SAMPLE_SHARE = 0.35


_SENSOR_ALIASES = {
    "gas": "gas_level",
    "gas_level": "gas_level",
    "temperature": "temperature",
    "temp": "temperature",
    "distance": "distance",
}


def approach_band(sensor):
    """The (low, high) reading range in which a trend can still matter.

    A gas reading of 100 will not reach the alarm in the second it takes to
    react, and a distance of 400 cm is not a wall yet. Only readings inside
    this band are close enough to their threshold for a slope to change the
    answer, which is what makes them worth sampling and what ``escalating_trends``
    tests against.
    """
    name = _SENSOR_ALIASES.get(sensor, sensor)

    if name == "gas_level":
        return (
            GAS_APPROACH_FRACTION * DEFAULT_THRESHOLDS["gas_level"],
            DEFAULT_THRESHOLDS["gas_level"],
        )

    if name == "temperature":
        return (
            SEVERE_TEMPERATURE - TEMPERATURE_APPROACH_STEP,
            SEVERE_TEMPERATURE,
        )

    if name == "distance":
        return (
            DEFAULT_THRESHOLDS["distance"],
            CLOSING_RANGE_CM,
        )

    raise ValueError(f"unknown sensor: {sensor!r}")


def escalating_trends(features):
    """Names of the trends that make this situation worse than its reading."""
    reasons = []

    gas = features.get("gas_level", 0.0)
    gas_slope = features.get("gas_slope", 0.0)

    gas_low, _ = approach_band("gas_level")

    if gas_slope >= GAS_CLIMB_RATE and gas >= gas_low:
        reasons.append("GAS_CLIMBING_TOWARD_HAZARD")

    temperature = features.get("temperature", 0.0)
    temperature_slope = features.get("temperature_slope", 0.0)

    temperature_low, _ = approach_band("temperature")

    if temperature_slope >= TEMPERATURE_CLIMB_RATE and temperature >= temperature_low:
        reasons.append("TEMPERATURE_CLIMBING_TOWARD_SEVERE")

    distance = features.get("distance", 0.0)
    closing = features.get("distance_closing_rate", 0.0)

    distance_low, distance_high = approach_band("distance")

    if (
        closing >= CLOSING_DISTANCE_RATE
        and distance_low <= distance <= distance_high
    ):
        reasons.append("CLOSING_ON_STRUCTURE")

    return tuple(reasons)


def expert_priority(features):
    """LOW / MEDIUM / HIGH as an operator would label it, trend included.

    Never below ``rule_priority``: the deployed floor would override such a
    label anyway, so teaching one would be teaching a lie.
    """
    base = rule_priority(features)

    if not escalating_trends(features):
        return base

    index = min(
        SEVERITY[base] + ESCALATION_STEPS,
        SEVERITY[PRIORITY_LEVELS[-1]],
    )

    return PRIORITY_LEVELS[index]
