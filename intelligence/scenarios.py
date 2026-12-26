"""Hand-authored critical scenarios for the priority model.

Every scenario here is a situation a rescue operator would care about that the
threshold rules in ``intelligence.rules`` get wrong, or get right for the wrong
reason. They are the reason a learned model can be better than the rules: the
rules only look at the latest reading, and these cases are about direction and
speed.

``signals`` names the feature that makes the case what it is, and its expected
sign, so a test can prove the scenario still means what its name says.

The deployed system refuses to report a priority below the rule answer, so
``expert_label`` is never below it either; where an expert would be more relaxed
than the rules, the scenario records the rule answer and says so in the
rationale instead of teaching a downgrade that could never be shown.
"""

from intelligence.features import SensorTrendTracker, build_features
from intelligence.sensor_fusion import SENSOR_RANGES, assess_situation


CRITICAL_SCENARIOS = (
    {
        "name": "rising_gas_towards_threshold",
        "rationale": (
            "Gas is climbing about 85 units/s but has not crossed the 400 "
            "hazard threshold yet. A single reading says LOW; the trend says "
            "it will cross in about a second."
        ),
        "readings": (
            (0.0, {"gas_level": 120, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 200, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 290, "temperature": 30, "distance": 150}),
        ),
        "signals": {"gas_slope": "positive"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "fast_closing_on_structure",
        "rationale": (
            "Distance drops 300 to 140 cm in two seconds. Nothing is inside "
            "the 20 cm obstacle threshold, so the rules report LOW while the "
            "robot is closing on something at 80 cm/s."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 300}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 220}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 140}),
        ),
        "signals": {"distance_closing_rate": "positive"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "fire_developing_gas_and_heat",
        "rationale": (
            "Temperature reaches 74 C, just under the severe 75 C cut-off and "
            "rising 12 C/s while gas also climbs. The rules see one hazard and "
            "report MEDIUM; both trends together are a fire developing."
        ),
        "readings": (
            (0.0, {"gas_level": 150, "temperature": 50, "distance": 200}),
            (1.0, {"gas_level": 210, "temperature": 62, "distance": 200}),
            (2.0, {"gas_level": 270, "temperature": 74, "distance": 200}),
        ),
        "signals": {
            "gas_slope": "positive",
            "temperature_slope": "positive",
        },
        "expert_label": "HIGH",
    },
    {
        "name": "gas_over_threshold_and_closing",
        "rationale": (
            "Gas just crosses 400 while distance falls 120 to 70 cm. The rules "
            "report a hazard-only MEDIUM; gas plus closing on structure is "
            "exactly the combination the rules reserve for HIGH when it happens "
            "inside 20 cm, and the trend shows it will."
        ),
        "readings": (
            (0.0, {"gas_level": 250, "temperature": 30, "distance": 120}),
            (1.0, {"gas_level": 330, "temperature": 30, "distance": 95}),
            (2.0, {"gas_level": 410, "temperature": 30, "distance": 70}),
        ),
        "signals": {
            "gas_slope": "positive",
            "distance_closing_rate": "positive",
        },
        "expert_label": "HIGH",
    },
    {
        "name": "obstacle_creep",
        "rationale": (
            "Distance falls 60 to 30 cm at 15 cm/s and is still outside the "
            "20 cm threshold, so the rules report LOW while the robot walks "
            "into a wall a second later."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 60}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 45}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 30}),
        ),
        "signals": {"distance_closing_rate": "positive"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "consistent_drift_all_sensors",
        "rationale": (
            "Gas, temperature and distance all drift the same unsafe way at "
            "once. No threshold fires, so the rules report LOW, but three "
            "agreeing trends are stronger evidence than any one reading."
        ),
        "readings": (
            (0.0, {"gas_level": 200, "temperature": 35, "distance": 200}),
            (1.0, {"gas_level": 230, "temperature": 38, "distance": 190}),
            (2.0, {"gas_level": 260, "temperature": 41, "distance": 180}),
        ),
        "signals": {
            "gas_slope": "positive",
            "temperature_slope": "positive",
            "distance_closing_rate": "positive",
        },
        "expert_label": "MEDIUM",
    },
    {
        "name": "temperature_climbing_towards_severe",
        "rationale": (
            "Temperature is 72 C, just under the 75 C severe cut-off, and "
            "rising 10 C/s. Above 50 C the rules already report MEDIUM and "
            "cannot see the climb; two seconds later this is a severe case."
        ),
        "readings": (
            (0.0, {"gas_level": 150, "temperature": 52, "distance": 200}),
            (1.0, {"gas_level": 150, "temperature": 62, "distance": 200}),
            (2.0, {"gas_level": 150, "temperature": 72, "distance": 200}),
        ),
        "signals": {"temperature_slope": "positive"},
        "expert_label": "HIGH",
    },
    {
        "name": "gas_climbing_fast_from_safe",
        "rationale": (
            "Gas goes 150 to 350 in two seconds at 100 units/s while still "
            "below the 400 threshold. The rules say LOW; at that rate the "
            "alarm sounds half a second later."
        ),
        "readings": (
            (0.0, {"gas_level": 150, "temperature": 28, "distance": 250}),
            (1.0, {"gas_level": 250, "temperature": 28, "distance": 250}),
            (2.0, {"gas_level": 350, "temperature": 28, "distance": 250}),
        ),
        "signals": {"gas_slope": "positive"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "slow_approach_from_far",
        "rationale": (
            "Closing at 10 cm/s from 400 cm. There is nothing to react to for "
            "half a minute, so the LOW answer is correct and the model must "
            "not learn that any positive closing rate is dangerous."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 400}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 390}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 380}),
        ),
        "signals": {"distance_closing_rate": "positive"},
        "expert_label": "LOW",
    },
    {
        "name": "steady_heat_no_development",
        "rationale": (
            "Temperature is a flat 66 C, above the 50 C hazard threshold but "
            "not climbing. The rules report MEDIUM and the trend is zero, so "
            "the answer must stay MEDIUM rather than being talked up to HIGH "
            "by level alone."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 66, "distance": 150}),
            (1.0, {"gas_level": 100, "temperature": 66, "distance": 150}),
            (2.0, {"gas_level": 100, "temperature": 66, "distance": 150}),
        ),
        "signals": {},
        "expert_label": "MEDIUM",
    },
    {
        "name": "steady_gas_under_threshold",
        "rationale": (
            "Gas sits at 380, just under the 400 hazard threshold, and is not "
            "moving. Nothing is wrong yet, so the answer stays LOW even though "
            "the reading is close to the alarm."
        ),
        "readings": (
            (0.0, {"gas_level": 380, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 380, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 380, "temperature": 30, "distance": 150}),
        ),
        "signals": {},
        "expert_label": "LOW",
    },
    {
        "name": "gas_high_but_falling",
        "rationale": (
            "Gas is well above the hazard threshold but dropping 190 units/s: "
            "the space is clearing. MEDIUM, not HIGH, and the model must not "
            "treat a high reading as automatically worse."
        ),
        "readings": (
            (0.0, {"gas_level": 900, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 700, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 520, "temperature": 30, "distance": 150}),
        ),
        "signals": {"gas_slope": "negative"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "cooling_from_hot",
        "rationale": (
            "The space was 90 C and is cooling to 66 C. Still above the 50 C "
            "hazard threshold so the rules say MEDIUM, and the falling trend "
            "is no reason to raise it."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 90, "distance": 150}),
            (1.0, {"gas_level": 100, "temperature": 78, "distance": 150}),
            (2.0, {"gas_level": 100, "temperature": 66, "distance": 150}),
        ),
        "signals": {"temperature_slope": "negative"},
        "expert_label": "MEDIUM",
    },
    {
        "name": "stable_clean_room",
        "rationale": (
            "Everything flat and safe. LOW, and the reference case the model "
            "must never raise."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
        ),
        "signals": {},
        "expert_label": "LOW",
    },
    {
        "name": "clean_room_with_trends_going_safe",
        "rationale": (
            "Temperature 42 falling to 30 with everything else flat. All three "
            "sensors are valid and nothing is near a threshold. This is the "
            "anchor that stops the model learning that any trend at all means "
            "MEDIUM."
        ),
        "readings": (
            (0.0, {"gas_level": 90, "temperature": 42, "distance": 320}),
            (1.0, {"gas_level": 90, "temperature": 36, "distance": 320}),
            (2.0, {"gas_level": 90, "temperature": 30, "distance": 320}),
        ),
        "signals": {"temperature_slope": "negative"},
        "expert_label": "LOW",
    },
    {
        "name": "severe_gas_stable",
        "rationale": (
            "Gas is at 900 and not moving. HIGH on the first reading alone; "
            "the flat trend must not talk the model out of it."
        ),
        "readings": (
            (0.0, {"gas_level": 900, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 900, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 900, "temperature": 30, "distance": 150}),
        ),
        "signals": {},
        "expert_label": "HIGH",
    },
    {
        "name": "weak_person_detection_recent",
        "rationale": (
            "A 0.65-confidence person detection half a second old. Below the "
            "0.7 threshold so the rules say MEDIUM, which is right, but the "
            "freshness is what makes it worth keeping."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
        ),
        "cv": {
            "person_detected": True,
            "confidence": 0.65,
            "timestamp": 1.5,
        },
        "signals": {},
        "expert_label": "MEDIUM",
    },
    {
        "name": "weak_person_detection_stale",
        "rationale": (
            "The same weak detection, four minutes old. An expert would relax, "
            "but the rule answer is already MEDIUM and the deployed system "
            "cannot go below the rules, so MEDIUM is recorded and the large "
            "cv_age is left for the model to weigh."
        ),
        "readings": (
            (0.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (1.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
            (2.0, {"gas_level": 100, "temperature": 30, "distance": 150}),
        ),
        "cv": {
            "person_detected": True,
            "confidence": 0.65,
            "timestamp": -238.0,
        },
        "signals": {},
        "expert_label": "MEDIUM",
    },
)


def scenario_features(scenario, rng=None, jitter=0.0):
    """Build the v2 feature vector for one authored scenario.

    ``rng`` and ``jitter`` produce the perturbed variants used for training;
    leaving them out reproduces the scenario exactly as written.
    """
    tracker = SensorTrendTracker()
    sensor_data = {}
    now = 0.0

    for timestamp, readings in scenario["readings"]:
        now = timestamp

        for name, value in readings.items():
            if rng is not None and jitter:
                value = value * (1.0 + rng.uniform(-jitter, jitter))

            minimum, maximum = SENSOR_RANGES[name]
            value = min(max(value, minimum), maximum)

            tracker.add(name, value, timestamp)
            sensor_data[name] = round(value, 1)

    usable_assessment = assess_situation(sensor_data)
    usable = {
        name: value
        for name, value in sensor_data.items()
        if usable_assessment["data_quality"].get(name) == "VALID"
    }
    assessment = assess_situation(usable)

    cv = scenario.get("cv") or {}

    snapshot = {
        "usable": usable,
        "sensors_valid": len(usable),
        "sensors_missing": 0,
        "sensors_stale": 0,
        "obstacle_detected": bool(assessment["obstacles"]),
        "hazard_detected": assessment["hazard_detected"],
        "cv_person_detected": bool(cv.get("person_detected", False)),
        "cv_confidence": float(cv.get("confidence", 0.0)),
        "cv_timestamp": cv.get("timestamp"),
    }

    return build_features(snapshot, tracker, now=now)
