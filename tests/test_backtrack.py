import unittest

from intelligence.backtrack import (
    DEFAULT_RETREAT_PRIORITY,
    BacktrackPlanner,
    bearing_deg,
    haversine_m,
)


# Three points roughly 111 m apart, walking north-east along the equator.
A = (0.0, 0.0)
B = (0.0, 0.001)
C = (0.0, 0.002)


class TestGeometry(unittest.TestCase):

    def test_one_degree_of_latitude_is_about_111_km(self):
        distance = haversine_m(0.0, 0.0, 1.0, 0.0)

        self.assertAlmostEqual(distance, 111195.0, delta=200.0)

    def test_same_point_is_zero(self):
        self.assertEqual(haversine_m(0.0, 0.0, 0.0, 0.0), 0.0)

    def test_bearing_due_north(self):
        self.assertAlmostEqual(bearing_deg(0.0, 0.0, 1.0, 0.0), 0.0, places=3)

    def test_bearing_due_east(self):
        self.assertAlmostEqual(bearing_deg(0.0, 0.0, 0.0, 1.0), 90.0, places=3)

    def test_bearing_due_south(self):
        self.assertAlmostEqual(
            bearing_deg(1.0, 0.0, 0.0, 0.0),
            180.0,
            places=3,
        )

    def test_bearing_due_west(self):
        self.assertAlmostEqual(
            bearing_deg(0.0, 1.0, 0.0, 0.0),
            270.0,
            places=3,
        )


class TestTrailRecording(unittest.TestCase):

    def test_first_point_is_kept(self):
        planner = BacktrackPlanner()

        self.assertTrue(planner.record(1.0, *A))
        self.assertEqual(planner.trail_length, 1)

    def test_nearby_point_is_not_kept(self):
        planner = BacktrackPlanner(min_spacing_m=5.0)

        planner.record(1.0, *A)

        # ~0.22 m away, below the 5 m spacing.
        self.assertFalse(planner.record(2.0, 0.0, 0.000002))
        self.assertEqual(planner.trail_length, 1)

    def test_distant_point_is_kept(self):
        planner = BacktrackPlanner(min_spacing_m=5.0)

        planner.record(1.0, *A)

        self.assertTrue(planner.record(2.0, *B))
        self.assertEqual(planner.trail_length, 2)

    def test_nearby_point_still_updates_metadata(self):
        planner = BacktrackPlanner(min_spacing_m=5.0)

        planner.record(1.0, *A, heading=10, priority="LOW")
        planner.record(2.0, *A, heading=20, priority="HIGH")

        self.assertEqual(planner.trail_length, 1)

        status = planner.status()

        self.assertEqual(status["trail_points"], 1)

    def test_trail_distance_accumulates(self):
        planner = BacktrackPlanner()

        planner.record(1.0, *A)
        planner.record(2.0, *B)
        planner.record(3.0, *C)

        # Two ~111 m legs.
        self.assertAlmostEqual(
            planner.trail_distance_m,
            222.4,
            delta=1.0,
        )

    def test_trail_memory_is_bounded(self):
        planner = BacktrackPlanner(max_points=3, min_spacing_m=0.0)

        for step in range(10):
            planner.record(float(step), 0.0, step * 0.001)

        self.assertEqual(planner.trail_length, 3)

    def test_zero_spacing_keeps_every_point(self):
        planner = BacktrackPlanner(min_spacing_m=0.0)

        for step in range(5):
            planner.record(float(step), 0.0, step * 0.001)

        self.assertEqual(planner.trail_length, 5)

    def test_out_of_range_position_is_rejected(self):
        planner = BacktrackPlanner()

        with self.assertRaises(ValueError):
            planner.record(1.0, 95.0, 0.0)

        with self.assertRaises(ValueError):
            planner.record(1.0, 0.0, 200.0)

    def test_non_numeric_position_is_rejected(self):
        planner = BacktrackPlanner()

        with self.assertRaises(ValueError):
            planner.record(1.0, None, 0.0)


class TestRetreatTriggers(unittest.TestCase):

    def test_default_trigger_is_high(self):
        self.assertEqual(DEFAULT_RETREAT_PRIORITY, "HIGH")

    def test_high_priority_triggers_retreat(self):
        planner = BacktrackPlanner()

        triggered, reason = planner.should_retreat(priority="HIGH")

        self.assertTrue(triggered)
        self.assertEqual(reason, "PRIORITY_HIGH")

    def test_medium_priority_does_not_trigger_retreat(self):
        planner = BacktrackPlanner()

        triggered, reason = planner.should_retreat(priority="MEDIUM")

        self.assertFalse(triggered)
        self.assertIsNone(reason)

    def test_low_priority_does_not_trigger_retreat(self):
        planner = BacktrackPlanner()

        self.assertFalse(planner.should_retreat(priority="LOW")[0])

    def test_lost_link_triggers_retreat(self):
        planner = BacktrackPlanner()

        triggered, reason = planner.should_retreat(link_ok=False)

        self.assertTrue(triggered)
        self.assertEqual(reason, "LINK_LOST")

    def test_lost_link_triggers_even_on_low_priority(self):
        planner = BacktrackPlanner()

        triggered, reason = planner.should_retreat(
            priority="LOW",
            link_ok=False,
        )

        self.assertTrue(triggered)
        self.assertEqual(reason, "LINK_LOST")

    def test_unknown_priority_is_rejected(self):
        planner = BacktrackPlanner()

        with self.assertRaises(ValueError):
            planner.should_retreat(priority="CRITICAL")

    def test_lower_threshold_can_be_configured(self):
        planner = BacktrackPlanner(retreat_priority="MEDIUM")

        triggered, reason = planner.should_retreat(priority="MEDIUM")

        self.assertTrue(triggered)
        self.assertEqual(reason, "PRIORITY_MEDIUM")


class TestRetreatBehaviour(unittest.TestCase):

    def build_trail(self):
        planner = BacktrackPlanner()

        planner.record(1.0, *A)
        planner.record(2.0, *B)
        planner.record(3.0, *C)

        return planner

    def test_retreat_reverses_the_trail(self):
        planner = self.build_trail()

        waypoints = planner.begin_retreat("PRIORITY_HIGH")

        self.assertEqual(planner.state, BacktrackPlanner.RETREATING)
        self.assertEqual(planner.reason, "PRIORITY_HIGH")
        self.assertEqual(len(waypoints), 2)

        # Newest position (C) is where the vehicle is, so the first waypoint
        # is the one before it.
        self.assertAlmostEqual(waypoints[0]["lat"], B[0])
        self.assertAlmostEqual(waypoints[0]["lon"], B[1])
        self.assertAlmostEqual(waypoints[-1]["lat"], A[0])
        self.assertAlmostEqual(waypoints[-1]["lon"], A[1])

    def test_retreat_without_movement_completes_immediately(self):
        planner = BacktrackPlanner()

        planner.record(1.0, *A)
        planner.begin_retreat()

        self.assertEqual(planner.state, BacktrackPlanner.COMPLETE)
        self.assertEqual(planner.remaining_waypoints(), 0)

    def test_next_waypoint_without_position_returns_the_first(self):
        planner = self.build_trail()
        planner.begin_retreat()

        waypoint = planner.next_waypoint()

        self.assertAlmostEqual(waypoint["lon"], B[1])

    def test_reached_waypoints_are_skipped(self):
        planner = self.build_trail()
        planner.begin_retreat()

        # Standing on B: the waypoint is consumed and A comes next.
        waypoint = planner.next_waypoint(*B)

        self.assertAlmostEqual(waypoint["lon"], A[1])
        self.assertEqual(planner.remaining_waypoints(), 1)

    def test_retreat_completes_at_the_first_recorded_point(self):
        planner = self.build_trail()
        planner.begin_retreat()

        planner.next_waypoint(*B)

        self.assertIsNone(planner.next_waypoint(*A))
        self.assertEqual(planner.state, BacktrackPlanner.COMPLETE)
        self.assertEqual(planner.remaining_waypoints(), 0)

    def test_next_waypoint_is_none_while_idle(self):
        planner = self.build_trail()

        self.assertIsNone(planner.next_waypoint(*B))

    def test_bearing_points_back_towards_the_trail(self):
        planner = self.build_trail()
        planner.begin_retreat()

        bearing = planner.bearing_to_next(*C)

        # B is due west of C.
        self.assertAlmostEqual(bearing, 270.0, places=3)

    def test_bearing_is_none_while_idle(self):
        planner = self.build_trail()

        self.assertIsNone(planner.bearing_to_next(*C))

    def test_consider_starts_a_retreat(self):
        planner = self.build_trail()

        reason = planner.consider(priority="HIGH")

        self.assertEqual(reason, "PRIORITY_HIGH")
        self.assertEqual(planner.state, BacktrackPlanner.RETREATING)

    def test_consider_keeps_progress_when_already_retreating(self):
        planner = self.build_trail()

        planner.consider(priority="HIGH")
        planner.next_waypoint(*B)

        self.assertEqual(planner.remaining_waypoints(), 1)

        planner.consider(priority="HIGH")

        self.assertEqual(planner.remaining_waypoints(), 1)

    def test_consider_does_not_restart_a_completed_retreat(self):
        planner = self.build_trail()

        planner.consider(priority="HIGH")
        planner.next_waypoint(*B)
        planner.next_waypoint(*A)

        self.assertEqual(planner.state, BacktrackPlanner.COMPLETE)

        reason = planner.consider(priority="HIGH")

        self.assertEqual(reason, "PRIORITY_HIGH")
        self.assertEqual(planner.state, BacktrackPlanner.COMPLETE)
        self.assertEqual(planner.remaining_waypoints(), 0)

    def test_consider_does_nothing_on_a_safe_priority(self):
        planner = self.build_trail()

        self.assertIsNone(planner.consider(priority="LOW"))
        self.assertEqual(planner.state, BacktrackPlanner.IDLE)

    def test_cancel_keeps_the_trail(self):
        planner = self.build_trail()
        planner.begin_retreat()

        planner.cancel()

        self.assertEqual(planner.state, BacktrackPlanner.IDLE)
        self.assertIsNone(planner.reason)
        self.assertEqual(planner.remaining_waypoints(), 0)
        self.assertEqual(planner.trail_length, 3)

    def test_a_cancelled_retreat_can_be_started_again(self):
        planner = self.build_trail()
        planner.begin_retreat()
        planner.next_waypoint(*B)
        planner.cancel()

        planner.consider(priority="HIGH")

        self.assertEqual(planner.state, BacktrackPlanner.RETREATING)
        self.assertEqual(planner.remaining_waypoints(), 2)

    def test_clear_forgets_everything(self):
        planner = self.build_trail()
        planner.begin_retreat()

        planner.clear()

        self.assertEqual(planner.state, BacktrackPlanner.IDLE)
        self.assertEqual(planner.trail_length, 0)
        self.assertEqual(planner.remaining_waypoints(), 0)
        self.assertIsNone(planner.reason)

    def test_status_reports_the_mission_state(self):
        planner = self.build_trail()

        status = planner.status()

        self.assertEqual(status["state"], BacktrackPlanner.IDLE)
        self.assertIsNone(status["reason"])
        self.assertEqual(status["trail_points"], 3)
        self.assertEqual(status["remaining_waypoints"], 0)
        self.assertAlmostEqual(status["trail_distance_m"], 222.4, delta=1.0)


class TestConfiguration(unittest.TestCase):

    def test_max_points_must_allow_a_retreat(self):
        with self.assertRaises(ValueError):
            BacktrackPlanner(max_points=1)

    def test_negative_spacing_is_rejected(self):
        with self.assertRaises(ValueError):
            BacktrackPlanner(min_spacing_m=-1)

    def test_invalid_retreat_priority_is_rejected(self):
        with self.assertRaises(ValueError):
            BacktrackPlanner(retreat_priority="CRITICAL")

    def test_non_positive_tolerance_is_rejected(self):
        with self.assertRaises(ValueError):
            BacktrackPlanner(waypoint_tolerance_m=0)


if __name__ == "__main__":
    unittest.main()
