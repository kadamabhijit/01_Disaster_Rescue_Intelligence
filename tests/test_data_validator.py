import unittest

from intelligence.data_validator import (
    check_data,
    check_freshness,
    check_validity,
    validate_data,
)


class TestCheckData(unittest.TestCase):

    def test_none_is_missing_and_values_are_available(self):
        result = check_data({"missing": None, "zero": 0, "value": 1.5})

        self.assertEqual(result["missing"], "MISSING")
        self.assertEqual(result["zero"], "AVAILABLE")
        self.assertEqual(result["value"], "AVAILABLE")


class TestCheckFreshness(unittest.TestCase):

    def test_fresh_and_stale(self):
        result = check_freshness(
            {"fresh": 99.0, "stale": 90.0},
            100.0,
            max_age=2.0,
        )

        self.assertEqual(result["fresh"], "FRESH")
        self.assertEqual(result["stale"], "STALE")

    def test_missing_invalid_and_absent_messages(self):
        result = check_freshness(
            {"missing_time": None, "bad_time": "invalid"},
            100.0,
            expected_messages=["missing_time", "bad_time", "absent"],
        )

        self.assertEqual(result["missing_time"], "INVALID_TIME")
        self.assertEqual(result["bad_time"], "INVALID_TIME")
        self.assertEqual(result["absent"], "MISSING")

    def test_future_timestamp_is_invalid(self):
        result = check_freshness({"future": 101.0}, 100.0)

        self.assertEqual(result["future"], "INVALID_TIME")

    def test_non_finite_current_time_is_rejected(self):
        with self.assertRaises(ValueError):
            check_freshness({}, float("nan"))

    def test_negative_max_age_is_rejected(self):
        with self.assertRaises(ValueError):
            check_freshness({}, 100.0, max_age=-1)


class TestCheckValidity(unittest.TestCase):

    def test_ranges_unknown_names_and_missing_values(self):
        result = check_validity(
            {
                "roll": 0,
                "pitch": 200,
                "unknown": 1,
                "missing": None,
                "bad_value": "invalid",
            }
        )

        self.assertEqual(result["roll"], "VALID")
        self.assertEqual(result["pitch"], "INVALID")
        self.assertEqual(result["unknown"], "NOT_CHECKED")
        self.assertEqual(result["missing"], "MISSING")
        self.assertEqual(result["bad_value"], "NOT_CHECKED")

    def test_non_numeric_value_for_a_known_field_is_invalid(self):
        result = check_validity({"roll": "invalid"})

        self.assertEqual(result["roll"], "INVALID")


class TestValidateData(unittest.TestCase):

    def test_returns_all_three_sections(self):
        result = validate_data(
            {"roll": 0},
            {"roll": 99.0},
            100.0,
        )

        self.assertEqual(result["availability"]["roll"], "AVAILABLE")
        self.assertEqual(result["freshness"]["roll"], "FRESH")
        self.assertEqual(result["validity"]["roll"], "VALID")


if __name__ == "__main__":
    unittest.main()
