import unittest

from intelligence.features import (
    FEATURE_NAMES,
    SensorTrendTracker,
    build_features,
    cv_age_seconds,
)


class TestSensorTrendTracker(unittest.TestCase):

    def test_unknown_sensor_is_rejected(self):
        tracker = SensorTrendTracker()

        with self.assertRaises(ValueError):
            tracker.add("humidity", 50, 0.0)

    def test_none_reading_is_ignored(self):
        tracker = SensorTrendTracker()

        self.assertFalse(tracker.add("gas_level", None, 0.0))
        self.assertEqual(tracker.sample_counts()["gas_level"], 0)

    def test_non_finite_reading_is_rejected(self):
        tracker = SensorTrendTracker()

        with self.assertRaises(ValueError):
            tracker.add("gas_level", float("nan"), 0.0)

    def test_rate_needs_two_samples(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 100, 0.0)

        self.assertIsNone(tracker.rate("gas_level"))

    def test_rate_is_change_per_second(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 100, 0.0)
        tracker.add("gas_level", 200, 2.0)

        self.assertAlmostEqual(tracker.rate("gas_level"), 50.0)

    def test_falling_value_reports_negative_rate(self):
        tracker = SensorTrendTracker()

        tracker.add("temperature", 90, 0.0)
        tracker.add("temperature", 66, 2.0)

        self.assertAlmostEqual(tracker.rate("temperature"), -12.0)

    def test_too_short_a_span_has_no_rate(self):
        tracker = SensorTrendTracker(min_span_s=0.25)

        tracker.add("gas_level", 100, 0.0)
        tracker.add("gas_level", 900, 0.1)

        self.assertIsNone(tracker.rate("gas_level"))

    def test_repeated_timestamp_is_ignored(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 100, 1.0)
        self.assertFalse(tracker.add("gas_level", 900, 1.0))

        self.assertEqual(tracker.sample_counts()["gas_level"], 1)

    def test_out_of_order_timestamp_is_ignored(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 100, 1.0)
        self.assertFalse(tracker.add("gas_level", 900, 0.5))

        self.assertIsNone(tracker.rate("gas_level"))

    def test_window_bounds_the_history(self):
        tracker = SensorTrendTracker(window=2)

        tracker.add("gas_level", 100, 0.0)
        tracker.add("gas_level", 200, 1.0)
        tracker.add("gas_level", 300, 2.0)

        self.assertEqual(tracker.sample_counts()["gas_level"], 2)
        self.assertAlmostEqual(tracker.rate("gas_level"), 100.0)

    def test_reset_clears_history(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 100, 0.0)
        tracker.add("gas_level", 200, 1.0)
        tracker.reset()

        self.assertIsNone(tracker.rate("gas_level"))

    def test_window_must_allow_a_trend(self):
        with self.assertRaises(ValueError):
            SensorTrendTracker(window=1)

    def test_negative_span_is_rejected(self):
        with self.assertRaises(ValueError):
            SensorTrendTracker(min_span_s=-1)


class TestCvAge(unittest.TestCase):

    def test_no_detection_has_no_age(self):
        """No sentinel: an age that does not exist is None, not -1."""
        self.assertIsNone(cv_age_seconds(False))

    def test_detection_without_timestamp_has_no_age(self):
        self.assertIsNone(cv_age_seconds(True, None, 10.0))

    def test_age_is_measured_from_the_timestamp(self):
        self.assertAlmostEqual(
            cv_age_seconds(True, 7.5, 10.0),
            2.5,
        )

    def test_future_timestamp_is_clamped(self):
        self.assertEqual(cv_age_seconds(True, 20.0, 10.0), 0.0)

    def test_missing_now_is_rejected(self):
        with self.assertRaises(ValueError):
            cv_age_seconds(True, 7.5, None)


class TestBuildFeatures(unittest.TestCase):

    def snapshot(self, **overrides):
        data = {
            "usable": {
                "gas_level": 100,
                "temperature": 30,
                "distance": 200,
            },
            "sensors_valid": 3,
            "sensors_missing": 0,
            "sensors_stale": 0,
            "obstacle_detected": False,
            "hazard_detected": False,
            "cv_person_detected": False,
            "cv_confidence": 0.0,
            "cv_timestamp": None,
        }
        data.update(overrides)
        return data

    def test_returns_every_feature(self):
        tracker = SensorTrendTracker()

        features = build_features(self.snapshot(), tracker, now=2.0)

        self.assertEqual(tuple(features), FEATURE_NAMES)

    def test_values_are_numeric(self):
        tracker = SensorTrendTracker()

        features = build_features(self.snapshot(), tracker, now=2.0)

        for name, value in features.items():
            self.assertIsInstance(
                value,
                (int, float),
                msg=f"{name} is not numeric",
            )

    def test_unavailable_readings_use_the_sentinel(self):
        tracker = SensorTrendTracker()

        features = build_features(self.snapshot(usable={}), tracker, now=2.0)

        self.assertEqual(features["gas_level"], 0.0)
        self.assertEqual(features["temperature_slope"], 0.0)
        self.assertEqual(features["distance_closing_rate"], 0.0)

    def test_approaching_reports_positive_closing_rate(self):
        tracker = SensorTrendTracker()

        tracker.add("distance", 300, 0.0)
        tracker.add("distance", 200, 2.0)

        features = build_features(self.snapshot(), tracker, now=2.0)

        self.assertAlmostEqual(features["distance_closing_rate"], 50.0)

    def test_retreating_reports_negative_closing_rate(self):
        tracker = SensorTrendTracker()

        tracker.add("distance", 100, 0.0)
        tracker.add("distance", 200, 2.0)

        features = build_features(self.snapshot(), tracker, now=2.0)

        self.assertAlmostEqual(features["distance_closing_rate"], -50.0)

    def test_rising_gas_is_visible_in_the_features(self):
        tracker = SensorTrendTracker()

        tracker.add("gas_level", 120, 0.0)
        tracker.add("gas_level", 290, 2.0)

        features = build_features(self.snapshot(), tracker, now=2.0)

        self.assertGreater(features["gas_slope"], 0)

    def test_cv_age_is_carried_through(self):
        tracker = SensorTrendTracker()

        features = build_features(
            self.snapshot(
                cv_person_detected=True,
                cv_confidence=0.9,
                cv_timestamp=1.0,
            ),
            tracker,
            now=2.0,
        )

        self.assertEqual(features["cv_person_detected"], 1)
        self.assertAlmostEqual(features["cv_age_seconds"], 1.0)

    def test_no_detection_keeps_the_age_column_neutral(self):
        """-1 used to encode the detection flag; the flag is now its own column."""
        tracker = SensorTrendTracker()

        features = build_features(self.snapshot(), tracker, now=2.0)

        self.assertEqual(features["cv_present"], 0)
        self.assertEqual(features["cv_age_seconds"], 0.0)

    def test_timestamped_detection_sets_presence(self):
        tracker = SensorTrendTracker()

        features = build_features(
            self.snapshot(
                cv_person_detected=True,
                cv_confidence=0.65,
                cv_timestamp=-238.0,
            ),
            tracker,
            now=2.0,
        )

        self.assertEqual(features["cv_present"], 1)
        self.assertAlmostEqual(features["cv_age_seconds"], 240.0)

    def test_detection_without_timestamp_is_present_but_not_timed(self):
        tracker = SensorTrendTracker()

        features = build_features(
            self.snapshot(cv_person_detected=True, cv_confidence=0.8),
            tracker,
            now=2.0,
        )

        self.assertEqual(features["cv_person_detected"], 1)
        self.assertEqual(features["cv_present"], 0)
        self.assertEqual(features["cv_age_seconds"], 0.0)

    def test_flags_become_zero_or_one(self):
        tracker = SensorTrendTracker()

        features = build_features(
            self.snapshot(
                hazard_detected=True,
                obstacle_detected=True,
            ),
            tracker,
            now=2.0,
        )

        self.assertEqual(features["hazard_detected"], 1)
        self.assertEqual(features["obstacle_detected"], 1)

    def test_negative_counts_are_rejected(self):
        tracker = SensorTrendTracker()

        with self.assertRaises(ValueError):
            build_features(
                self.snapshot(sensors_valid=-1),
                tracker,
                now=2.0,
            )


if __name__ == "__main__":
    unittest.main()
