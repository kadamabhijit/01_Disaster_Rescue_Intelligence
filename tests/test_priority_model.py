import unittest

from intelligence.priority_model import (
    FEATURE_NAMES,
    MODEL_CLASSES,
    predict_priority,
)
from intelligence.rules import SEVERITY


class TestPriorityModel(unittest.TestCase):
    def valid_features(self):
        return {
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

    def test_requires_all_features(self):
        with self.assertRaises(ValueError):
            predict_priority({"gas_level": 100})

    def test_rejects_non_finite_feature(self):
        features = self.valid_features()
        features["gas_level"] = float("nan")

        with self.assertRaises(ValueError):
            predict_priority(features)

    def test_rejects_invalid_cv_confidence(self):
        features = self.valid_features()
        features["cv_confidence"] = 1.5

        with self.assertRaises(ValueError):
            predict_priority(features)

    def test_feature_schema_has_ten_features(self):
        self.assertEqual(len(FEATURE_NAMES), 10)

    def test_returns_advisory_result(self):
        result = predict_priority(self.valid_features())

        self.assertTrue(result["advisory_only"])
        self.assertIn(result["priority"], MODEL_CLASSES)
        self.assertIn(
            result["data_quality_confidence"],
            ["LOW", "MEDIUM", "HIGH"],
        )
        self.assertIn(
            result["status"],
            ["OK", "MODEL_NOT_TRAINED"],
        )
        self.assertIn(
            result["agreement"],
            ["AGREE", "MODEL_ABOVE", "MODEL_BELOW", "NO_MODEL"],
        )

        if result["model_prediction"] is None:
            self.assertIsNone(result["model_confidence"])
        else:
            self.assertGreaterEqual(
                result["model_confidence"], 0.0
            )
            self.assertLessEqual(
                result["model_confidence"], 1.0
            )

    def test_gas_hazard_with_nearby_obstacle_is_high_priority(self):
        features = self.valid_features()
        features.update({
            "gas_level": 450,
            "distance": 15,
            "obstacle_detected": 1,
            "hazard_detected": 1,
        })

        result = predict_priority(features)

        self.assertEqual(result["priority"], "HIGH")
        self.assertEqual(result["rule_prediction"], "HIGH")

    def test_model_cannot_downgrade_an_obstacle(self):
        """An obstacle 15 cm away must never come back as LOW."""
        features = self.valid_features()
        features["distance"] = 15
        features["obstacle_detected"] = 1

        result = predict_priority(features)

        self.assertEqual(result["rule_prediction"], "MEDIUM")
        self.assertEqual(result["priority"], "MEDIUM")

    def test_priority_is_never_below_the_rule_baseline(self):
        cases = []

        for hazard in (0, 1):
            for obstacle in (0, 1):
                for cv in (0, 1):
                    for gas in (100, 450, 900):
                        for valid in (0, 2, 3):
                            features = self.valid_features()
                            features.update({
                                "hazard_detected": hazard,
                                "obstacle_detected": obstacle,
                                "cv_person_detected": cv,
                                "cv_confidence": 0.9 if cv else 0.0,
                                "gas_level": gas,
                                "sensors_valid": valid,
                                "sensors_missing": 3 - valid,
                            })
                            cases.append(features)

        for features in cases:
            result = predict_priority(features)

            self.assertGreaterEqual(
                SEVERITY[result["priority"]],
                SEVERITY[result["rule_prediction"]],
            )

    def test_agreement_and_floor_flags_match_the_predictions(self):
        features = self.valid_features()
        features.update({"distance": 15, "obstacle_detected": 1})

        result = predict_priority(features)

        if result["model_prediction"] is None:
            self.skipTest("Model artefact not available.")

        if result["model_prediction"] == result["rule_prediction"]:
            self.assertEqual(result["agreement"], "AGREE")
        elif (
            SEVERITY[result["model_prediction"]]
            > SEVERITY[result["rule_prediction"]]
        ):
            self.assertEqual(result["agreement"], "MODEL_ABOVE")
        else:
            self.assertEqual(result["agreement"], "MODEL_BELOW")

        self.assertEqual(
            result["safety_floor_applied"],
            result["priority"] != result["model_prediction"],
        )
        self.assertEqual(
            result["priority_source"],
            "rule_floor"
            if result["safety_floor_applied"]
            else "model",
        )


if __name__ == "__main__":
    unittest.main()