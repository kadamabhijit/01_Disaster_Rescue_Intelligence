import math
import threading

from intelligence.rules import SEVERITY

# A priority at or above this level triggers an automatic retreat.
DEFAULT_RETREAT_PRIORITY = "HIGH"

EARTH_RADIUS_M = 6371000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between two lat/lon points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = phi2 - phi1
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )

    return 2.0 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing from point 1 to point 2, degrees clockwise from north."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_lambda = math.radians(lon2 - lon1)

    y = math.sin(d_lambda) * math.cos(phi2)
    x = (
        math.cos(phi1) * math.sin(phi2)
        - math.sin(phi1) * math.cos(phi2) * math.cos(d_lambda)
    )

    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


class BacktrackPlanner:
    """Records a trail and produces the reverse path on demand."""

    IDLE = "IDLE"
    RETREATING = "RETREATING"
    COMPLETE = "COMPLETE"

    def __init__(
        self,
        max_points=2000,
        min_spacing_m=0.5,
        retreat_priority=DEFAULT_RETREAT_PRIORITY,
        waypoint_tolerance_m=0.5,
    ):
        if max_points < 2:
            raise ValueError("max_points must be at least 2.")

        if min_spacing_m < 0:
            raise ValueError("min_spacing_m must be non-negative.")

        if retreat_priority not in SEVERITY:
            raise ValueError(
                f"retreat_priority must be one of {sorted(SEVERITY)}."
            )

        if waypoint_tolerance_m <= 0:
            raise ValueError("waypoint_tolerance_m must be positive.")

        self.max_points = max_points
        self.min_spacing_m = min_spacing_m
        self.retreat_priority = retreat_priority
        self.waypoint_tolerance_m = waypoint_tolerance_m

        self._trail = []          # list of dicts, oldest first
        self._waypoints = []      # reverse of trail, consumed as we go
        self.state = self.IDLE
        self.reason = None

        # The live receiver records the trail in one thread and steps the
        # waypoints in another, so the shared lists need one lock.
        self._lock = threading.RLock()

    # -- recording ---------------------------------------------------------

    def record(self, timestamp, latitude, longitude, heading=None, priority=None):
        """Add a position to the trail. Returns True if it was kept."""
        for name, value in (
            ("latitude", latitude),
            ("longitude", longitude),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number.")

        if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
            raise ValueError("Latitude/longitude out of range.")

        with self._lock:
            if self._trail:
                last = self._trail[-1]
                moved = haversine_m(
                    last["lat"], last["lon"], latitude, longitude
                )

                if moved < self.min_spacing_m:
                    # Same place: update the metadata but do not add a point.
                    last["timestamp"] = timestamp
                    if heading is not None:
                        last["heading"] = heading
                    if priority is not None:
                        last["priority"] = priority
                    return False

            self._trail.append(
                {
                    "timestamp": timestamp,
                    "lat": float(latitude),
                    "lon": float(longitude),
                    "heading": heading,
                    "priority": priority,
                }
            )

            # Bound memory on a long mission.
            if len(self._trail) > self.max_points:
                del self._trail[0]

            return True

    @property
    def trail_length(self):
        return len(self._trail)

    @property
    def trail_distance_m(self):
        total = 0.0
        for previous, current in zip(self._trail, self._trail[1:]):
            total += haversine_m(
                previous["lat"], previous["lon"], current["lat"], current["lon"]
            )
        return total

    # -- deciding ----------------------------------------------------------

    def should_retreat(self, priority=None, link_ok=True):
        """Decide whether to turn back. Returns (bool, reason)."""
        if not link_ok:
            return True, "LINK_LOST"

        if priority is not None:
            if priority not in SEVERITY:
                raise ValueError(f"Unknown priority: {priority!r}")

            if SEVERITY[priority] >= SEVERITY[self.retreat_priority]:
                return True, f"PRIORITY_{priority}"

        return False, None

    def consider(self, priority=None, link_ok=True):
        """Retreat if a trigger fires. Returns the reason, or None if staying.

        A retreat is only started from IDLE. While one is in progress the
        current waypoint list is kept, and once it has COMPLETEd a still-active
        trigger does not send the vehicle back out; call ``clear`` first to
        begin a new mission.
        """
        trigger, reason = self.should_retreat(priority=priority, link_ok=link_ok)

        if not trigger:
            return None

        if self.state == self.IDLE:
            self.begin_retreat(reason)

        return reason

    # -- retreating --------------------------------------------------------

    def begin_retreat(self, reason="MANUAL"):
        """Build the reverse path and enter RETREATING."""
        self.reason = reason

        with self._lock:
            # Everything except the newest point: that is where the vehicle is.
            reversed_trail = list(reversed(self._trail[:-1]))

            self._waypoints = [
                {
                    "lat": point["lat"],
                    "lon": point["lon"],
                    "priority": point["priority"],
                }
                for point in reversed_trail
            ]

            if not self._waypoints:
                # Nothing to go back to: we have not moved far enough yet.
                self.state = self.COMPLETE
            else:
                self.state = self.RETREATING

            return list(self._waypoints)

    def next_waypoint(self, latitude=None, longitude=None):
        """Return the next waypoint to drive to, or None when the trail is done.

        If a current position is supplied, waypoints already reached are
        discarded first, so this is safe to call at any rate.
        """
        with self._lock:
            if self.state != self.RETREATING:
                return None

            if latitude is not None and longitude is not None:
                while self._waypoints:
                    target = self._waypoints[0]
                    distance = haversine_m(
                        latitude, longitude, target["lat"], target["lon"]
                    )
                    if distance <= self.waypoint_tolerance_m:
                        self._waypoints.pop(0)
                    else:
                        break

            if not self._waypoints:
                self.state = self.COMPLETE
                return None

            return dict(self._waypoints[0])

    def bearing_to_next(self, latitude, longitude):
        """Compass bearing toward the next waypoint, for the navigation layer."""
        target = self.next_waypoint(latitude, longitude)

        if target is None:
            return None

        return bearing_deg(latitude, longitude, target["lat"], target["lon"])

    def remaining_waypoints(self):
        with self._lock:
            return len(self._waypoints)

    def cancel(self):
        """Abandon a retreat, keeping the trail."""
        with self._lock:
            self.state = self.IDLE
            self.reason = None
            self._waypoints = []

    def clear(self):
        """Forget everything: new mission."""
        with self._lock:
            self._trail = []
            self._waypoints = []
            self.state = self.IDLE
            self.reason = None

    def status(self):
        with self._lock:
            return {
                "state": self.state,
                "reason": self.reason,
                "trail_points": len(self._trail),
                "trail_distance_m": round(self.trail_distance_m, 2),
                "remaining_waypoints": len(self._waypoints),
            }