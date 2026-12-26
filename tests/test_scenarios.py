import random
import unittest

from intelligence.rules import PRIORITY_LEVELS, SEVERITY, rule_priority
from intelligence.scenarios import CRITICAL_SCENARIOS, scenario_features
from intelligence.sensor_fusion import SENSOR_RANGES


def rule_answer(scenario):
    return rule_priority(scenario_features(scenario))


class TestScenarioData(unittest.TestCase):

    def test_scenario_names_are_unique(self):
        names = [scenario["name"] for scenario in CRITICAL_SCENARIOS]

        self.assertEqual(len(names), len(set(names)))

    def test_every_scenario_is_complete(self):
        for scenario in CRITICAL_SCENARIOS:
            self.assertGreaterEqual(
                len(scenario["readings"]),
                2,
                msg=scenario["name"],
            )
            self.assertIn(scenario["expert_label"], PRIORITY_LEVELS)
            self.assertTrue(scenario["rationale"].strip())

            for _, readings in scenario["readings"]:
                self.assertEqual(
                    set(readings),
                    set(SENSOR_RANGES),
                    msg=scenario["name"],
                )

    def test_readings_are_inside_sensor_ranges(self):
        for scenario in CRITICAL_SCENARIOS:
            for _, readings in scenario["readings"]:
                for name, value in readings.items():
                    minimum, maximum = SENSOR_RANGES[name]

                    self.assertGreaterEqual(value, minimum)
                    self.assertLessEqual(value, maximum)

    def test_timestamps_increase(self):
        for scenario in CRITICAL_SCENARIOS:
            times = [timestamp for timestamp, _ in scenario["readings"]]

            self.assertEqual(times, sorted(times))
            self.assertEqual(len(times), len(set(times)))

    def test_expert_label_is_never_below_the_rule_answer(self):
        """A label the deployed safety floor would override teaches nothing."""
        for scenario in CRITICAL_SCENARIOS:
            self.assertGreaterEqual(
                SEVERITY[scenario["expert_label"]],
                SEVERITY[rule_answer(scenario)],
                msg=scenario["name"],
            )

    def test_the_set_contains_cases_the_rules_under_call(self):
        raising = [
            scenario["name"]
            for scenario in CRITICAL_SCENARIOS
            if SEVERITY[scenario["expert_label"]]
            > SEVERITY[rule_answer(scenario)]
        ]

        self.assertGreaterEqual(len(raising), 4, msg=raising)

    def test_the_set_contains_anchor_cases(self):
        anchors = [
            scenario["name"]
            for scenario in CRITICAL_SCENARIOS
            if SEVERITY[scenario["expert_label"]]
            == SEVERITY[rule_answer(scenario)]
        ]

        self.assertGreaterEqual(len(anchors), 3, msg=anchors)

    def test_signals_point_the_way_the_name_claims(self):
        for scenario in CRITICAL_SCENARIOS:
            features = scenario_features(scenario)

            for name, direction in scenario.get("signals", {}).items():
                message = f"{scenario['name']}:{name}"

                if direction == "positive":
                    self.assertGreater(
                        features[name],
                        0,
                        msg=message,
                    )
                elif direction == "negative":
                    self.assertLess(
                        features[name],
                        0,
                        msg=message,
                    )
                else:
                    self.fail(f"Unknown direction {direction!r}")

    def test_perturbed_variants_stay_near_the_authored_values(self):
        scenario = CRITICAL_SCENARIOS[0]

        exact = scenario_features(scenario)
        perturbed = scenario_features(
            scenario,
            rng=random.Random("variant"),
            jitter=0.02,
        )

        self.assertAlmostEqual(
            exact["gas_level"],
            perturbed["gas_level"],
            delta=exact["gas_level"] * 0.05 + 1,
        )

    def test_perturbed_variants_keep_the_case_intact(self):
        """Jitter must not turn a raising case into an anchor."""
        for scenario in CRITICAL_SCENARIOS:
            for variant in range(8):
                features = scenario_features(
                    scenario,
                    rng=random.Random(f"{scenario['name']}:{variant}"),
                    jitter=0.02,
                )

                self.assertGreaterEqual(
                    SEVERITY[scenario["expert_label"]],
                    SEVERITY[rule_priority(features)],
                    msg=f"{scenario['name']}:{variant}",
                )


if __name__ == "__main__":
    unittest.main()
