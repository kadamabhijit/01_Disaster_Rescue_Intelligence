"""Stateful mission layer tying the sensor pipeline to retreat planning.

Each batch module does one job: ``pipeline`` turns one packet into an
assessment, ``features``/``priority_model`` add trend awareness, and
``backtrack`` plans the reverse path. This controller is the piece that keeps
the per-mission state (trend history and trail) and applies them in order, so a
HIGH priority or a lost link actually starts a retreat instead of only being
reported.
"""

import time

from intelligence.backtrack import (
    BacktrackPlanner,
    bearing_deg,
    haversine_m,
)
from intelligence.features import SensorTrendTracker
from intelligence.pipeline import process_sensor_packet


class MissionController:
    """Turns a stream of sensor packets and positions into mission decisions."""

    def __init__(
        self,
        tracker=None,
        planner=None,
        model="v2",
        max_age=2.0,
    ):
        if model not in ("v1", "v2"):
            raise ValueError("model must be 'v1' or 'v2'.")

        self.tracker = (
            tracker if tracker is not None else SensorTrendTracker()
        )
        self.planner = (
            planner if planner is not None else BacktrackPlanner()
        )
        self.model = model
        self.max_age = max_age

    def record_position(
        self,
        timestamp,
        latitude,
        longitude,
        heading=None,
    ):
        """Add a position to the retreat trail. Returns True if it was kept."""
        return self.planner.record(
            timestamp,
            latitude,
            longitude,
            heading=heading,
        )

    def update(
        self,
        sensor_data,
        last_update,
        current_time=None,
        position=None,
        link_ok=True,
        cv_person_detected=False,
        cv_confidence=0.0,
        cv_timestamp=None,
    ):
        """Assess one packet, then decide whether the mission should retreat.

        ``position`` is ``(latitude, longitude)`` when it is known. Without it
        the priority is still assessed, but no trail point is recorded and no
        waypoint can be returned.
        """
        if current_time is None:
            current_time = time.monotonic()

        assessment = process_sensor_packet(
            sensor_data=sensor_data,
            last_update=last_update,
            current_time=current_time,
            max_age=self.max_age,
            cv_person_detected=cv_person_detected,
            cv_confidence=cv_confidence,
            tracker=self.tracker,
            model=self.model,
            cv_timestamp=cv_timestamp,
        )

        priority = assessment["priority_estimate"]["priority"]

        if position is not None:
            latitude, longitude = position
            self.planner.record(
                current_time,
                latitude,
                longitude,
                priority=priority,
            )

        reason = self.planner.consider(
            priority=priority,
            link_ok=link_ok,
        )

        retreating = self.planner.state == BacktrackPlanner.RETREATING

        next_waypoint = None
        next_leg = None

        if retreating and position is not None:
            next_waypoint = self.planner.next_waypoint(*position)

            if next_waypoint is not None:
                # The navigation layer needs a direction and a length, not only
                # a coordinate: that is what turns a waypoint into a command.
                next_leg = {
                    "latitude": next_waypoint["lat"],
                    "longitude": next_waypoint["lon"],
                    "distance_m": round(
                        haversine_m(
                            position[0],
                            position[1],
                            next_waypoint["lat"],
                            next_waypoint["lon"],
                        ),
                        2,
                    ),
                    "bearing_deg": round(
                        bearing_deg(
                            position[0],
                            position[1],
                            next_waypoint["lat"],
                            next_waypoint["lon"],
                        ),
                        1,
                    ),
                }

        return {
            "assessment": assessment,
            "retreat": {
                "active": retreating,
                "state": self.planner.state,
                "reason": reason or self.planner.reason,
                "remaining_waypoints": (
                    self.planner.remaining_waypoints()
                ),
                "next_waypoint": next_waypoint,
                "next_leg": next_leg,
            },
        }

    def status(self):
        """Current retreat state and trail statistics."""
        return self.planner.status()
