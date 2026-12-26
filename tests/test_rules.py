import unittest

from intelligence.rules import (
    CV_PERSON_CONFIDENCE_THRESHOLD,
    rule_priority,
    severity,
)


def features(**overrides):
    base = {
        "gas_level": 100,
        "temperature": 25,
        "distance": 100,
        "sensors_valid": 3,
        "sensors_missing": 0,
        "sensors_stale": 0,
        "obstacle_detected": 0,
        "hazard_detected": 0,
        "cv_person_detected": 0,
        "cv_confidence": 0.0,
    }

    base.update(overrides)

    return base


class TestRulePriority(unittest.TestCase):

    def test_clean_scene_is_low(self):
        self.assertEqual(rule_priority(features()), "LOW")

    def test_single_hazard_is_medium(self):
        self.assertEqual(
            rule_priority(features(hazard_detected=1)),
            "MEDIUM",
        )

    def test_single_obstacle_is_medium(self):
        self.assertEqual(
            rule_priority(
                features(obstacle_detected=1, distance=15)
            ),
            "MEDIUM",
        )

    def test_hazard_and_obstacle_together_are_high(self):
        self.assertEqual(
            rule_priority(
                features(hazard_detected=1, obstacle_detected=1)
            ),
            "HIGH",
        )

    def test_severe_gas_is_high(self):
        self.assertEqual(
            rule_priority(features(gas_level=900)),
            "HIGH",
        )

    def test_severe_temperature_is_high(self):
        self.assertEqual(
            rule_priority(features(temperature=80)),
            "HIGH",
        )

    def test_severe_gas_is_ignored_without_a_valid_reading(self):
        self.assertEqual(
            rule_priority(
                features(
                    gas_level=900,
                    sensors_valid=0,
                    sensors_missing=3,
                )
            ),
            "MEDIUM",
        )

    def test_degraded_sensors_are_at_least_medium(self):
        self.assertEqual(
            rule_priority(
                features(sensors_valid=2, sensors_missing=1)
            ),
            "MEDIUM",
        )

    def test_confident_person_detection_is_high(self):
        self.assertEqual(
            rule_priority(
                features(
                    cv_person_detected=1,
                    cv_confidence=CV_PERSON_CONFIDENCE_THRESHOLD,
                )
            ),
            "HIGH",
        )

        self.assertEqual(
            rule_priority(
                features(
                    cv_person_detected=1,
                    cv_confidence=0.95,
                )
            ),
            "HIGH",
        )

    def test_low_confidence_person_detection_is_medium(self):
        self.assertEqual(
            rule_priority(
                features(
                    cv_person_detected=1,
                    cv_confidence=0.4,
                )
            ),
            "MEDIUM",
        )

    def test_person_detection_threshold_is_inclusive(self):
        just_below = CV_PERSON_CONFIDENCE_THRESHOLD - 0.01

        self.assertEqual(
            rule_priority(
                features(
                    cv_person_detected=1,
                    cv_confidence=just_below,
                )
            ),
            "MEDIUM",
        )

    def test_severity_ordering(self):
        self.assertLess(severity("LOW"), severity("MEDIUM"))
        self.assertLess(severity("MEDIUM"), severity("HIGH"))


if __name__ == "__main__":
    unittest.main()
