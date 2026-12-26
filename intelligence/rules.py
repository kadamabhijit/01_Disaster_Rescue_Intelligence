
"""Deterministic rule baseline for priority classification.

This ladder is no longer the decider. The learned model in
``intelligence.priority_model`` makes the call, and this module supplies:

* the comparison baseline, so every disagreement is reported rather than hidden;
* the safety floor, so the model may raise priority but never lower it.

Keeping both in one place also gives the training script a single source of
labels, instead of a second copy that can drift away from this one.
"""

PRIORITY_LEVELS = ("LOW", "MEDIUM", "HIGH")

SEVERITY = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
REVERSE_SEVERITY = {value: name for name, value in SEVERITY.items()}

# Thresholds used by the original label generator. These are kept separate from
# the hazard thresholds in sensor_fusion.DEFAULT_THRESHOLDS on purpose: the
# generator's "severe" cut-offs are stricter than the hazard cut-offs.
SEVERE_GAS_LEVEL = 800
SEVERE_TEMPERATURE = 75
EXPECTED_SENSOR_COUNT = 3

# A person detection at or above this confidence is treated as a confirmed
# find and outranks every non-critical condition: locating a person is the
# mission objective, not a side observation.
CV_PERSON_CONFIDENCE_THRESHOLD = 0.7


def rule_priority(features):
    """Return LOW / MEDIUM / HIGH using the original rule ladder.

    ``features`` must contain the same keys as
    ``intelligence.priority_model.FEATURE_NAMES``.
    """
    hazard = bool(features.get("hazard_detected", 0))
    obstacle = bool(features.get("obstacle_detected", 0))
    cv_detected = bool(features.get("cv_person_detected", 0))

    cv_confident = (
        cv_detected
        and features.get("cv_confidence", 0.0)
        >= CV_PERSON_CONFIDENCE_THRESHOLD
    )

    valid_count = features.get("sensors_valid", 0)

    severe_gas = (
        features.get("gas_level", 0) >= SEVERE_GAS_LEVEL
        and valid_count > 0
    )
    severe_temperature = (
        features.get("temperature", 0) >= SEVERE_TEMPERATURE
        and valid_count > 0
    )

    if hazard and obstacle:
        return "HIGH"

    if (
        severe_gas
        or severe_temperature
        or cv_confident
        or (hazard and cv_detected)
        or (obstacle and cv_detected)
    ):
        return "HIGH"

    if hazard or obstacle or cv_detected or valid_count < EXPECTED_SENSOR_COUNT:
        return "MEDIUM"

    return "LOW"


def severity(priority):
    """Numeric severity, for ordering and comparison."""
    return SEVERITY[priority]


if __name__ == "__main__":
    examples = [
        {"gas_level": 900, "temperature": 30, "distance": 100,
         "sensors_valid": 3, "sensors_missing": 0, "sensors_stale": 0,
         "obstacle_detected": 0, "hazard_detected": 1,
         "cv_person_detected": 0, "cv_confidence": 0.0},
        {"gas_level": 100, "temperature": 30, "distance": 100,
         "sensors_valid": 3, "sensors_missing": 0, "sensors_stale": 0,
         "obstacle_detected": 0, "hazard_detected": 0,
         "cv_person_detected": 0, "cv_confidence": 0.0},
    ]

    for example in examples:
        print(rule_priority(example), example["gas_level"])