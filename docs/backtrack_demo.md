> **Simulation note:** This demonstration uses synthetic readings and simulated coordinates. It verifies the Python decision and route-planning logic only; it does not control a physical drone or rover.

# Backtracking Demonstration — Captured Output

Proof that the return path is real behaviour, not a diagram: one synthetic
mission runs end to end through the live decision path and the vehicle comes
back along the trail it recorded.

**Path exercised by the run:**

```text
sensor packet -> process_sensor_packet -> v2 model + rule safety floor
              -> MissionController -> BacktrackPlanner -> reverse waypoints
```

**Reproduce:**

```bash
python -m intelligence.backtrack_demo
```

The script exits with a non-zero status if the run does not show a retreat, a
reverse waypoint list and a return to the starting point, so this output cannot
drift silently from the code. `python -m pytest -q` covers the same modules.

**Scenario (simulated, no hardware):** the vehicle drives north from a point at
the VIT Vellore campus gate in six 40 m steps, 2 s apart. Gas climbs from 120 to
850, temperature from 30.0 to 33.0, and the obstacle ahead closes from 300 to
150. The last reading is a severe gas reading (the rule ladder's severe cutoff
is 800).

---

## Captured output

```text
BACKTRACKING DEMONSTRATION
==========================================================================
Synthetic mission, no hardware: the vehicle drives north from the VIT
Vellore campus gate while gas climbs and the obstacle gets closer.
Each step goes through the live path: pipeline -> v2 model + rule
floor -> mission controller -> backtrack planner.

OUTBOUND PHASE
--------------------------------------------------------------------------
step   t(s)   north   gas   temp  dist   rules      v2  final decided by
--------------------------------------------------------------------------
   0    0.0      0m   120   30.0   300     LOW     LOW    LOW      model
   1    2.0     40m   190   30.5   270     LOW     LOW    LOW      model
   2    4.0     80m   260   31.0   240     LOW  MEDIUM MEDIUM      model
   3    6.0    120m   330   31.5   210     LOW  MEDIUM MEDIUM      model
   4    8.0    160m   400   32.0   180     LOW  MEDIUM MEDIUM      model
   5   10.0    200m   850   33.0   150    HIGH    HIGH   HIGH      model

RETREAT DECISION
--------------------------------------------------------------------------
Step 5 (200 m north, t = 10.0 s): priority HIGH.
Retreat reason      : PRIORITY_HIGH
Trail points kept   : 6 (the vehicle stops recording where it is now)
Waypoints queued    : 5 (one per earlier point, nearest first)

RETREAT PHASE  (recorded trail, newest point first)
--------------------------------------------------------------------------
leg  latitude  longitude  leg distance  bearing
--------------------------------------------------------------------------
  1  12.97064   79.15590        40.0 m  180.0 deg
  2  12.97028   79.15590        40.0 m  180.0 deg
  3  12.96992   79.15590        40.0 m  180.0 deg
  4  12.96956   79.15590        40.0 m  180.0 deg
  5  12.96920   79.15590        40.0 m  180.0 deg

State               : COMPLETE (reason: PRIORITY_HIGH)
Waypoints remaining : 0
Distance from start : 0.00 m

PATH
--------------------------------------------------------------------------
        north
          ^
          | step 5  200 m  gas 850  HIGH    <- turn back here
          | step 4  160 m  gas 400  MEDIUM
          | step 3  120 m  gas 330  MEDIUM
          | step 2   80 m  gas 260  MEDIUM
          | step 1   40 m  gas 190  LOW
          | step 0    0 m  gas 120  LOW     <- start / end of retreat
          |
        south  (the return path is those points, in reverse)

VERIFICATION
--------------------------------------------------------------------------
  [PASS] the trail was recorded while driving
  [PASS] a retreat was triggered
  [PASS] no retreat happened before the trail was recorded
  [PASS] it triggered on PRIORITY_HIGH
  [PASS] every point before the vehicle became a waypoint
  [PASS] the model raised priority above the rules at least once
  [PASS] a step reached HIGH
  [PASS] the reverse legs point south
  [PASS] the retreat reached COMPLETE
  [PASS] the vehicle ended back at the start point

All 10 checks passed.
```

---

## The same retreat through the live UDP receiver

The demonstration above calls the controller directly. The receiver process was
also run for real: one process listened on `127.0.0.1:5099`, a second process
sent six packets with `tests/send_udp_test_packet.py`. Each packet carried the
same gas climb and a position 40 m further north, because there is no drone GPS
on this machine yet.

Receiver startup:

```text
UDP Sensor Intelligence Receiver
Listening on 127.0.0.1:5099
Press Ctrl+C to stop.

Retreat planning: on, model v1.
Position source: packet only.
```

The receiver printed this line as the sixth packet arrived:

```text
RETREAT (PRIORITY_HIGH): 5 waypoints left, next leg 40.0 m at 180.0 deg
```

and its JSON result for that packet ended with:

```json
"retreat": {
  "active": true,
  "state": "RETREATING",
  "reason": "PRIORITY_HIGH",
  "remaining_waypoints": 5,
  "next_waypoint": {
    "lat": 12.970640000000001,
    "lon": 79.1559,
    "priority": "LOW"
  },
  "next_leg": {
    "latitude": 12.970640000000001,
    "longitude": 79.1559,
    "distance_m": 40.03,
    "bearing_deg": 180.0
  }
}
```

This is the same behaviour as the demo, but reached through the real socket,
the real packet validation and the real duplicate check. `python -m pytest -q`
covers that path in `tests/test_udp_receiver_logic.py`.

## What this shows

**1. Timestamped trail recording.** Every point is stored with the timestamp of
the packet that produced it (`0.0 s` … `10.0 s`), its position and the priority
assigned at that moment. No point is recorded after the retreat begins, so the
return path is exactly the path driven outwards.

**2. The model contributes, and the rules still hold the floor.** Steps 0–4 are
LOW to the rule ladder: gas is under the 400 hazard cutoff the whole way and the
obstacle stays beyond 20. The v2 model sees what the ladder cannot — gas rising
and the obstacle closing — and raises steps 2–4 to MEDIUM. At step 5 the severe
gas reading makes the rules say HIGH, and the final priority is still HIGH: the
model may raise the rule answer, never lower it.

**3. A retreat is triggered by a decision, not by a timer.** `PRIORITY_HIGH`
comes from the rule ladder's severe-gas branch; a lost link produces
`LINK_LOST` through the same entry point (`BacktrackPlanner.consider`).

**4. The reverse path is generated from the trail.** Six recorded points produce
five queued waypoints: every point except the newest one, which is where the
vehicle already is. Each leg is 40.0 m on a bearing of 180.0 deg — due south,
the reverse of the outbound heading.

**5. The retreat terminates on its own.** Waypoints are popped as each is
reached, the state moves to `COMPLETE` once the list empties, and the final
position is 0.00 m from the start point. Nothing external has to declare the
retreat finished.

## What this does not show

* It is **simulated data**. There is no drone or rover in the loop yet and no
  real disaster-site recording, so this demonstrates the logic, not field
  accuracy. The live run uses a position inside each packet for the same
  reason; the MAVLink path in `drone/gps_tracker.py` has unit tests but has not
  run against a vehicle.
* The trail is a straight line north, so every bearing is 180.0 deg. A curved
  trail would show varying bearings; `haversine_m` and `bearing_deg` are the
  functions that handle it and are covered separately in
  `tests/test_backtrack.py`.
* Navigation is not simulated beyond following waypoints: there is no obstacle
  avoidance, no wind or speed model, and the vehicle is assumed to reach each
  waypoint exactly.
* The planner drives the vehicle back to the **oldest recorded point**, which is
  the start only because this mission began recording there. A mission that
  starts recording mid-flight returns to its first recorded point.
