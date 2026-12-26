import unittest

from intelligence.features import SensorTrendTracker, build_features
from intelligence.labels import escalating_trends, expert_priority
from intelligence.rules import SEVERITY, rule_priority
from intelligence.scenarios import CRITICAL_SCENARIOS, scenario_features
from intelligence.sensor_fusion import assess_situation


def build(
    gas=100.0,
    temperature=30.0,
    distance=200.0,
    gas_slope=0.0,
    temperature_slope=0.0,
    closing=0.0,
):
    """A feature vector whose final values and slopes say what was asked."""
    usable = {
        "gas_level": gas,
        "temperature": temperature,
        "distance": distance,
    }
    assessment = assess_situation(usable)

    tracker = SensorTrendTracker()
    tracker.add("gas_level", gas - gas_slope * 2.0, 0.0)
    tracker.add("gas_level", gas, 2.0)
    tracker.add("temperature", temperature - temperature_slope * 2.0, 0.0)
    tracker.add("temperature", temperature, 2.0)
    tracker.add("distance", distance + closing * 2.0, 0.0)
    tracker.add("distance", distance, 2.0)

    return build_features(
        {
            "usable": usable,
            "sensors_valid": 3,
            "hazard_detected": assessment["hazard_detected"],
            "obstacle_detected": bool(assessment["obstacles"]),
        },
        tracker,
        now=2.0,
    )


class TestEscalatingTrends(unittest.TestCase):

    def test_steady_scene_has_no_trend(self):
        self.assertEqual(escalating_trends(build()), ())

    def test_gas_climbing_near_the_threshold_escalates(self):
        self.assertIn(
            "GAS_CLIMBING_TOWARD_HAZARD",
            escalating_trends(build(gas=290.0, gas_slope=85.0)),
        )

    def test_gas_climbing_far_from_the_threshold_does_not(self):
        self.assertEqual(
            escalating_trends(build(gas=100.0, gas_slope=85.0)),
            (),
        )

    def test_falling_gas_does_not_escalate(self):
        self.assertEqual(
            escalating_trends(build(gas=700.0, gas_slope=-190.0)),
            (),
        )

    def test_temperature_climbing_near_severe_escalates(self):
        self.assertIn(
            "TEMPERATURE_CLIMBING_TOWARD_SEVERE",
            escalating_trends(build(temperature=72.0, temperature_slope=10.0)),
        )

    def test_closing_within_reacting_range_escalates(self):
        self.assertIn(
            "CLOSING_ON_STRUCTURE",
            escalating_trends(build(distance=140.0, closing=80.0)),
        )

    def test_closing_from_far_away_does_not(self):
        self.assertEqual(
            escalating_trends(build(distance=400.0, closing=80.0)),
            (),
        )


class TestExpertPriority(unittest.TestCase):

    def test_clean_scene_is_low(self):
        self.assertEqual(expert_priority(build()), "LOW")

    def test_rising_gas_raises_a_low_scene_by_one_level(self):
        features = build(gas=290.0, gas_slope=85.0)

        self.assertEqual(rule_priority(features), "LOW")
        self.assertEqual(expert_priority(features), "MEDIUM")

    def test_rising_temperature_raises_a_medium_scene_by_one_level(self):
        features = build(temperature=72.0, temperature_slope=10.0)

        self.assertEqual(rule_priority(features), "MEDIUM")
        self.assertEqual(expert_priority(features), "HIGH")

    def test_a_high_scene_cannot_go_higher(self):
        features = build(gas=900.0, gas_slope=85.0)

        self.assertEqual(rule_priority(features), "HIGH")
        self.assertEqual(expert_priority(features), "HIGH")

    def test_the_policy_never_lowers_the_rule_answer(self):
        for scenario in CRITICAL_SCENARIOS:
            features = scenario_features(scenario)

            self.assertGreaterEqual(
                SEVERITY[expert_priority(features)],
                SEVERITY[rule_priority(features)],
                msg=scenario["name"],
            )

    def test_the_policy_reproduces_every_authored_expert_label(self):
        """The scenarios are the policy's definition, not extra samples."""
        for scenario in CRITICAL_SCENARIOS:
            self.assertEqual(
                expert_priority(scenario_features(scenario)),
                scenario["expert_label"],
                msg=scenario["name"],
            )


if __name__ == "__main__":
    unittest.main()
