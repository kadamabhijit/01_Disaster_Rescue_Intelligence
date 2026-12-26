"""End-to-end backtracking demonstration (synthetic data).

The review asked for proof that the backtracking actually works, not just a
module that looks like it does. This script runs one complete mission through
the real decision path -- ``MissionController`` -> ``process_sensor_packet`` ->
v2 model with the rule safety floor -> ``BacktrackPlanner`` -- prints what the
system decided at every step, then drives the reverse path back to the start.

Everything here is simulated: there is no real drone or rover yet. The trail is
a straight northbound line from the VIT Vellore campus gate, 40 m per sample,
and the readings are a gas build-up from 120 to 850 with a closing obstacle
distance.

Run:

    python -m intelligence.backtrack_demo

The script exits with a non-zero status if the run does not show a retreat, a
reverse waypoint list and a return to the starting point.
"""

from intelligence.backtrack import bearing_deg, haversine_m
from intelligence.mission_controller import MissionController
from intelligence.rules import SEVERITY

START_LAT = 12.9692
START_LON = 79.1559

METRES_PER_DEGREE_LAT = 111_320.0
STEP_METRES = 40.0
SAMPLE_INTERVAL_S = 2.0

# (gas_level, temperature_c, distance_to_obstacle)
READINGS = (
    (120, 30.0, 300.0),
    (190, 30.5, 270.0),
    (260, 31.0, 240.0),
    (330, 31.5, 210.0),
    (400, 32.0, 180.0),
    (850, 33.0, 150.0),
)

EXPECTED_RETREAT_REASON = "PRIORITY_HIGH"


def position(step):
    """Latitude/longitude of a trail point, stepping north from the gate."""
    return (
        START_LAT + (step * STEP_METRES) / METRES_PER_DEGREE_LAT,
        START_LON,
    )


def packet(step):
    """One sensor packet, with all three readings sharing a timestamp."""
    gas_level, temperature, distance = READINGS[step]
    timestamp = round(step * SAMPLE_INTERVAL_S, 3)

    sensors = {
        "gas_level": float(gas_level),
        "temperature": float(temperature),
        "distance": float(distance),
    }

    return sensors, {name: timestamp for name in sensors}, timestamp


def drive_outbound(controller):
    """Advance along the trail until a retreat starts."""
    rows = []
    trigger = None

    for step in range(len(READINGS)):
        sensors, timestamps, now = packet(step)
        latitude, longitude = position(step)

        result = controller.update(
            sensors,
            timestamps,
            current_time=now,
            position=(latitude, longitude),
        )

        estimate = result["assessment"]["priority_estimate"]
        retreat = result["retreat"]

        rows.append(
            {
                "step": step,
                "t": now,
                "north_m": step * STEP_METRES,
                "gas": sensors["gas_level"],
                "temperature": sensors["temperature"],
                "distance": sensors["distance"],
                "rule": estimate["rule_prediction"],
                "model": estimate["model_prediction"],
                "final": estimate["priority"],
                "source": estimate["priority_source"],
            }
        )

        if retreat["active"]:
            trigger = {
                "step": step,
                "t": now,
                "north_m": step * STEP_METRES,
                "final": estimate["priority"],
                "reason": retreat["reason"],
                "trail_points": controller.planner.trail_length,
                "remaining": retreat["remaining_waypoints"],
            }
            break

    return rows, trigger


def drive_back(controller, start_position):
    """Follow the reverse waypoints, one leg at a time."""
    current = start_position
    rows = []

    for _ in range(controller.planner.trail_length + 1):
        waypoint = controller.planner.next_waypoint(*current)

        if waypoint is None:
            break

        rows.append(
            {
                "leg": len(rows) + 1,
                "lat": waypoint["lat"],
                "lon": waypoint["lon"],
                "leg_m": haversine_m(
                    current[0], current[1], waypoint["lat"], waypoint["lon"]
                ),
                "bearing": bearing_deg(
                    current[0], current[1], waypoint["lat"], waypoint["lon"]
                ),
            }
        )

        current = (waypoint["lat"], waypoint["lon"])

    return rows, current


def print_outbound(rows):
    print("OUTBOUND PHASE")
    print("-" * 74)
    print(
        f"{'step':>4} {'t(s)':>6} {'north':>7} {'gas':>5} {'temp':>6} "
        f"{'dist':>5} {'rules':>7} {'v2':>7} {'final':>6} {'decided by':>10}"
    )
    print("-" * 74)

    for row in rows:
        model = row["model"] if row["model"] is not None else "-"
        print(
            f"{row['step']:>4} {row['t']:>6.1f} {row['north_m']:>6.0f}m "
            f"{row['gas']:>5.0f} {row['temperature']:>6.1f} {row['distance']:>5.0f} "
            f"{row['rule']:>7} {model:>7} {row['final']:>6} {row['source']:>10}"
        )

    print()


def print_trigger(trigger):
    print("RETREAT DECISION")
    print("-" * 74)

    if trigger is None:
        print("No retreat was triggered.")
        print()
        return

    print(
        f"Step {trigger['step']} ({trigger['north_m']:.0f} m north, "
        f"t = {trigger['t']:.1f} s): priority {trigger['final']}."
    )
    print(f"Retreat reason      : {trigger['reason']}")
    print(
        f"Trail points kept   : {trigger['trail_points']} "
        "(the vehicle stops recording where it is now)"
    )
    print(
        f"Waypoints queued    : {trigger['remaining']} "
        "(one per earlier point, nearest first)"
    )
    print()


def print_reverse(rows, planner, final_position):
    print("RETREAT PHASE  (recorded trail, newest point first)")
    print("-" * 74)
    print(
        f"{'leg':>3} {'latitude':>9} {'longitude':>10} "
        f"{'leg distance':>13} {'bearing':>8}"
    )
    print("-" * 74)

    for row in rows:
        print(
            f"{row['leg']:>3} {row['lat']:>9.5f} {row['lon']:>10.5f} "
            f"{row['leg_m']:>11.1f} m {row['bearing']:>6.1f} deg"
        )

    print()

    status = planner.status()

    print(
        f"State               : {status['state']} (reason: {status['reason']})"
    )
    print(f"Waypoints remaining : {status['remaining_waypoints']}")
    print(
        f"Distance from start : "
        f"{haversine_m(final_position[0], final_position[1], *position(0)):.2f} m"
    )
    print()


def print_trail(rows, trigger):
    print("PATH")
    print("-" * 74)
    print("        north")
    print("          ^")

    for row in reversed(rows):
        if row["step"] == 0:
            marker = "  <- start / end of retreat"
        elif trigger is not None and row["step"] == trigger["step"]:
            marker = "  <- turn back here"
        else:
            marker = ""

        print(
            f"          | step {row['step']}  {row['north_m']:>3.0f} m  "
            f"gas {row['gas']:>3.0f}  {row['final']:<6}{marker}"
        )

    print("          |")
    print("        south  (the return path is those points, in reverse)")
    print()


def run_checks(controller, rows, trigger, back_rows, final_position, home_m):
    checks = [
        (
            "the trail was recorded while driving",
            controller.planner.trail_length == len(rows),
        ),
        ("a retreat was triggered", trigger is not None),
        (
            "no retreat happened before the trail was recorded",
            trigger is not None and trigger["step"] > 0,
        ),
    ]

    if trigger is not None:
        checks.append(
            (
                f"it triggered on {EXPECTED_RETREAT_REASON}",
                trigger["reason"] == EXPECTED_RETREAT_REASON,
            )
        )
        checks.append(
            (
                "every point before the vehicle became a waypoint",
                len(back_rows) == controller.planner.trail_length - 1,
            )
        )

    checks.append(
        (
            "the model raised priority above the rules at least once",
            any(
                SEVERITY[row["final"]] > SEVERITY[row["rule"]]
                for row in rows
            ),
        )
    )
    checks.append(
        (
            "a step reached HIGH",
            any(row["final"] == "HIGH" for row in rows),
        )
    )
    checks.append(
        (
            "the reverse legs point south",
            bool(back_rows)
            and all(160.0 <= row["bearing"] <= 200.0 for row in back_rows),
        )
    )
    checks.append(
        (
            "the retreat reached COMPLETE",
            controller.planner.state == controller.planner.COMPLETE,
        )
    )
    checks.append(
        (
            "the vehicle ended back at the start point",
            home_m < 1.0,
        )
    )

    print("VERIFICATION")
    print("-" * 74)

    failed = 0

    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        failed += 0 if ok else 1

    print()

    if failed:
        print(f"{failed} of {len(checks)} checks failed.")
        raise SystemExit(1)

    print(f"All {len(checks)} checks passed.")


def main():
    controller = MissionController(model="v2")

    print("BACKTRACKING DEMONSTRATION")
    print("=" * 74)
    print(
        "Synthetic mission, no hardware: the vehicle drives north from the VIT"
    )
    print(
        "Vellore campus gate while gas climbs and the obstacle gets closer."
    )
    print(
        "Each step goes through the live path: pipeline -> v2 model + rule"
    )
    print("floor -> mission controller -> backtrack planner.")
    print()

    rows, trigger = drive_outbound(controller)

    print_outbound(rows)
    print_trigger(trigger)

    if trigger is None:
        print("Nothing further to demonstrate without a retreat.")
        raise SystemExit(1)

    back_rows, final_position = drive_back(
        controller, position(trigger["step"])
    )

    home_m = haversine_m(
        final_position[0], final_position[1], *position(0)
    )

    print_reverse(back_rows, controller.planner, final_position)
    print_trail(rows, trigger)
    run_checks(
        controller, rows, trigger, back_rows, final_position, home_m
    )


if __name__ == "__main__":
    main()
