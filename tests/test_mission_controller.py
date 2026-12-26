import unittest

from intelligence.mission_controller import MissionController
from intelligence.pipeline import process_sensor_packet


def packet(gas_level, timestamp, temperature=30, distance=150):
    return (
        {
            "gas_level": gas_level,
            "temperature": temperature,
            "distance": distance,
        },
        {
            "gas_level": timestamp,
            "temperature": timestamp,
            "distance": timestamp,
        },
    )


class TestPipelineV2(unittest.TestCase):

    def test_default_model_is_v1(self):
        sensors, timestamps = packet(100, 100.0)

        result = process_sensor_packet(
            sensors,
            timestamps,
            100.0,
        )

        self.assertEqual(
            result["priority_estimate"]["model_version"],
            "v1",
        )
        self.assertNotIn("trend_features", result)

    def test_v2_accepts_a_trend_tracker(self):
        sensors, timestamps = packet(290, 100.0)

        result = process_sensor_packet(
            sensors,
            timestamps,
            100.0,
            model="v2",
        )

        self.assertEqual(
            result["priority_estimate"]["model_version"],
            "v2",
        )
        self.assertIn("trend_features", result)
        self.assertIn(
            "gas_slope",
            result["trend_features"],
        )

    def test_unknown_model_is_rejected(self):
        sensors, timestamps = packet(100, 100.0)

        with self.assertRaises(ValueError):
            process_sensor_packet(
                sensors,
                timestamps,
                100.0,
                model="v3",
            )

    def test_non_finite_cv_timestamp_is_rejected(self):
        sensors, timestamps = packet(100, 100.0)

        with self.assertRaises(ValueError):
            process_sensor_packet(
                sensors,
                timestamps,
                100.0,
                cv_timestamp=float("nan"),
            )


class TestMissionController(unittest.TestCase):

    def test_trend_aware_priority_reaches_the_live_path(self):
        """Rising gas below the threshold is LOW to the rules, MEDIUM to v2."""
        controller = MissionController(model="v2")

        for step, gas in enumerate((120, 200, 290)):
            sensors, timestamps = packet(float(gas), float(step))

            result = controller.update(
                sensors,
                timestamps,
                current_time=float(step),
                position=(12.9000 + step * 0.0001, 79.1000),
            )

        priority = result["assessment"]["priority_estimate"]

        self.assertEqual(priority["rule_prediction"], "LOW")
        self.assertEqual(priority["priority"], "MEDIUM")
        self.assertFalse(result["retreat"]["active"])

    def test_high_priority_starts_a_retreat_and_returns_a_waypoint(self):
        controller = MissionController(model="v2")

        first_sensors, first_timestamps = packet(100, 0.0)
        controller.update(
            first_sensors,
            first_timestamps,
            current_time=0.0,
            position=(12.9000, 79.1000),
        )

        severe_sensors, severe_timestamps = packet(900, 1.0)
        result = controller.update(
            severe_sensors,
            severe_timestamps,
            current_time=1.0,
            position=(12.9001, 79.1000),
        )

        self.assertEqual(
            result["assessment"]["priority_estimate"]["priority"],
            "HIGH",
        )
        self.assertTrue(result["retreat"]["active"])
        self.assertEqual(result["retreat"]["reason"], "PRIORITY_HIGH")
        self.assertIsNotNone(result["retreat"]["next_waypoint"])

    def test_lost_link_starts_a_retreat(self):
        controller = MissionController(model="v1")

        sensors, timestamps = packet(100, 0.0)
        controller.update(
            sensors,
            timestamps,
            current_time=0.0,
            position=(12.9000, 79.1000),
        )

        sensors, timestamps = packet(100, 1.0)
        result = controller.update(
            sensors,
            timestamps,
            current_time=1.0,
            position=(12.9001, 79.1000),
            link_ok=False,
        )

        self.assertEqual(result["retreat"]["reason"], "LINK_LOST")
        self.assertTrue(result["retreat"]["active"])

    def test_update_without_a_position_still_assesses(self):
        controller = MissionController(model="v2")

        sensors, timestamps = packet(450, 0.0)

        result = controller.update(
            sensors,
            timestamps,
            current_time=0.0,
        )

        self.assertIn(
            result["assessment"]["priority_estimate"]["priority"],
            ("LOW", "MEDIUM", "HIGH"),
        )
        self.assertIsNone(result["retreat"]["next_waypoint"])

    def test_retreat_reports_the_next_leg(self):
        """A retreat gives a distance and a bearing, not only a coordinate."""
        controller = MissionController(model="v1")

        sensors, timestamps = packet(100, 0.0)
        controller.update(
            sensors,
            timestamps,
            current_time=0.0,
            position=(12.9692, 79.1559),
        )

        sensors, timestamps = packet(900, 1.0)
        result = controller.update(
            sensors,
            timestamps,
            current_time=1.0,
            position=(12.9700, 79.1559),
        )

        leg = result["retreat"]["next_leg"]

        self.assertIsNotNone(leg)
        self.assertAlmostEqual(leg["latitude"], 12.9692, places=4)
        self.assertAlmostEqual(leg["longitude"], 79.1559, places=4)
        self.assertTrue(80.0 <= leg["distance_m"] <= 100.0)
        self.assertTrue(170.0 <= leg["bearing_deg"] <= 190.0)

    def test_invalid_model_is_rejected(self):
        with self.assertRaises(ValueError):
            MissionController(model="v3")


if __name__ == "__main__":
    unittest.main()
