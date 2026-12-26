"""Train and evaluate the v2 priority model.

This script never touches the live model. It writes ``priority_model_v2.joblib``
next to itself and prints a before/after comparison; wiring v2 into the live
pipeline is a separate step that has to be agreed first.

Two things make v2 different from v1:

* the feature vector includes rates of change and the age of the CV detection,
  which the rule ladder cannot see;
* the training set includes hand-authored critical scenarios, weighted heavily
  enough to matter, so the model can learn to raise priority where the rules
  under-call instead of merely reproducing them.
"""

import random
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from intelligence.features import (
    FEATURE_NAMES,
    SensorTrendTracker,
    build_features,
)
from intelligence.labels import (
    APPROACH_SAMPLE_SHARE,
    approach_band,
    expert_priority,
)
from intelligence.priority_model import predict_priority
from intelligence.rules import PRIORITY_LEVELS, SEVERITY, rule_priority
from intelligence.scenarios import CRITICAL_SCENARIOS, scenario_features
from intelligence.sensor_fusion import SENSOR_RANGES, assess_situation


MODEL_PATH_V2 = Path(__file__).with_name("priority_model_v2.joblib")

RANDOM_SEED = 42
BULK_SAMPLES = 15000
READINGS_PER_SCENARIO = 3
READING_INTERVAL_S = 1.0

# How fast each reading may move between two bulk readings, per second. These
# are realistic hardware rates, not a fraction of the sensor range: a gas sensor
# can climb 90 counts in a second in a real fire, a thermistor about 8 C, and a
# robot closing on a wall 60 cm. Bulk drift has to cover the same ground as the
# authored trends, otherwise the steep cases only ever appear in 176 authored
# samples and the tree satisfies them by carving level ranges instead of
# learning the trend.
MAX_DRIFT_PER_S = {
    "gas_level": 90.0,
    "temperature": 8.0,
    "distance": 60.0,
}

# Each authored scenario is repeated with small perturbations so the model sees
# the same situation slightly differently rather than once. More variants also
# give a trend cluster enough mass to earn splits of its own.
CRITICAL_VARIANTS = 10
CRITICAL_JITTER = 0.02

# Authored cases are a handful next to the bulk set, so each carries real
# weight. Without this the tree simply reproduces the rules. It is held to 20:
# measured at 60 the authored clusters dominate, and the tree separates them by
# reading level (steady 66 -> MEDIUM, climbing 72 -> HIGH) instead of by slope,
# so a climb to 66 was labelled HIGH by the policy but MEDIUM by the model.
CRITICAL_WEIGHT = 20.0

# v2 has to be able to split on a trend, which the 6-leaf v1 tree could not.
# Depths 7 to 12 were measured and the held-out accuracy stops improving past 8;
# deeper trees only add leaves the data does not support.
MAX_DEPTH = 8
MIN_SAMPLES_LEAF = 5

# The v1 feature vector, so the same sample can be judged by the live model.
V1_FEATURE_NAMES = (
    "gas_level",
    "temperature",
    "distance",
    "sensors_valid",
    "sensors_missing",
    "sensors_stale",
    "obstacle_detected",
    "hazard_detected",
    "cv_person_detected",
    "cv_confidence",
)

V1_COUNT_FEATURES = (
    "sensors_valid",
    "sensors_missing",
    "sensors_stale",
    "obstacle_detected",
    "hazard_detected",
    "cv_person_detected",
)


def _clamp(name, value):
    minimum, maximum = SENSOR_RANGES[name]
    return min(max(value, minimum), maximum)


def _snapshot(sensor_data, counts, tracker, cv, now):
    usable_assessment = assess_situation(sensor_data)
    usable = {
        name: value
        for name, value in sensor_data.items()
        if usable_assessment["data_quality"].get(name) == "VALID"
    }
    assessment = assess_situation(usable)

    cv = cv or {}

    return build_features(
        {
            "usable": usable,
            "sensors_valid": counts["valid"],
            "sensors_missing": counts["missing"],
            "sensors_stale": counts["stale"],
            "obstacle_detected": bool(assessment["obstacles"]),
            "hazard_detected": assessment["hazard_detected"],
            "cv_person_detected": bool(cv.get("person_detected", False)),
            "cv_confidence": float(cv.get("confidence", 0.0)),
            "cv_timestamp": cv.get("timestamp"),
        },
        tracker,
        now=now,
    )


def bulk_sample(rng):
    """One random scene, labelled by the trend-aware policy (nobody authored it)."""
    sensor_data = {}
    counts = {"valid": 0, "missing": 0, "stale": 0}
    tracker = SensorTrendTracker()

    for name, (minimum, maximum) in SENSOR_RANGES.items():
        state = rng.choices(
            ["VALID", "MISSING", "STALE"],
            weights=[80, 10, 10],
        )[0]

        if state != "VALID":
            counts["stale" if state == "STALE" else "missing"] += 1
            sensor_data[name] = None
            continue

        counts["valid"] += 1

        drift = MAX_DRIFT_PER_S[name]

        # Most scenes are steady; a third drift at a hardware-plausible rate.
        rate = 0.0 if rng.random() < 0.7 else rng.uniform(-drift, drift)

        # Cluster *drifting* scenes so their latest reading lands in the approach
        # band: that is where a slope can still change the answer, so it is where
        # the tree needs contrast between a climb and its steady counterpart. It
        # must be the latest reading, not the start: anchoring the start above
        # 63 C means a temperature climb always ends higher still, so the pair
        # (steady 66, climbing to 66) never exists and the tree splits on level.
        # Steady scenes stay uniform over the whole range, otherwise the set
        # fills with level-only readings sitting just under a threshold.
        if rate != 0.0 and rng.random() < APPROACH_SAMPLE_SHARE:
            band_low, band_high = approach_band(name)
            latest = rng.uniform(band_low, band_high)
            start = _clamp(
                name,
                latest - rate * (READINGS_PER_SCENARIO - 1) * READING_INTERVAL_S,
            )
        else:
            start = rng.uniform(minimum, maximum)
        last = start

        for step in range(READINGS_PER_SCENARIO):
            last = _clamp(name, start + rate * step * READING_INTERVAL_S)
            tracker.add(name, last, step * READING_INTERVAL_S)

        sensor_data[name] = round(last, 1)

    cv = None

    if rng.random() < 0.5:
        cv = {
            "person_detected": True,
            "confidence": round(rng.uniform(0.5, 1.0), 3),
            "timestamp": round(rng.uniform(0.0, 2.0), 3),
        }

    now = (READINGS_PER_SCENARIO - 1) * READING_INTERVAL_S

    features = _snapshot(sensor_data, counts, tracker, cv, now)

    return features, expert_priority(features)


def critical_samples():
    """The authored scenarios, each with its perturbed variants and its label."""
    samples = []

    for scenario in CRITICAL_SCENARIOS:
        variants = [None] + [
            random.Random(f"{scenario['name']}:{variant}")
            for variant in range(CRITICAL_VARIANTS)
        ]

        for rng in variants:
            features = scenario_features(
                scenario,
                rng=rng,
                jitter=CRITICAL_JITTER,
            )

            label = max(
                (
                    scenario["expert_label"],
                    expert_priority(features),
                ),
                key=lambda name: SEVERITY[name],
            )

            samples.append((features, label))

    return samples


def v1_view(features):
    """Re-shape a v2 feature vector into the vector the live model expects."""
    view = {}

    for name in V1_FEATURE_NAMES:
        value = features[name]
        view[name] = int(value) if name in V1_COUNT_FEATURES else float(value)

    return view


def report(title, truth, prediction):
    matrix = confusion_matrix(
        truth,
        prediction,
        labels=list(PRIORITY_LEVELS),
    )

    print(f"\n{title}")
    print(f"  accuracy: {accuracy_score(truth, prediction):.3f}")
    print("  confusion (rows = truth, columns = LOW / MEDIUM / HIGH):")

    for label, row in zip(PRIORITY_LEVELS, matrix):
        print(f"    {label:6s} {list(int(value) for value in row)}")

    for index, label in enumerate(PRIORITY_LEVELS):
        total = matrix[index].sum()
        recall = "n/a" if total == 0 else f"{matrix[index][index] / total:.3f}"
        print(f"  recall {label:6s}: {recall} (n={int(total)})")


def main():
    rng = random.Random(RANDOM_SEED)

    bulk = [bulk_sample(rng) for _ in range(BULK_SAMPLES)]
    critical = critical_samples()

    samples = bulk + critical
    weights = [1.0] * len(bulk) + [CRITICAL_WEIGHT] * len(critical)
    labels = [label for _, label in samples]

    print("Training data")
    print(f"  bulk synthetic scenes : {len(bulk)}")
    print(f"  authored critical     : {len(critical)}")
    print(f"  label distribution    : {dict(Counter(labels))}")

    absent = set(PRIORITY_LEVELS) - set(labels)

    if absent:
        raise ValueError(
            f"Training data is missing classes: {sorted(absent)}"
        )

    vectors = [
        [features[name] for name in FEATURE_NAMES]
        for features, _ in samples
    ]

    train_index, test_index = train_test_split(
        range(len(samples)),
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=labels,
    )

    # No class_weight="balanced". LOW is the rarest class, so balancing gives it
    # roughly 14x weight and level splits that separate a clean scene become
    # cheaper than trend splits. Measured, that drove gas slope and temperature
    # slope to 0.000 importance and held LOW recall at 0.69 while every authored
    # trend case was still met by carving level ranges. Leaving the weights alone
    # is what makes the slopes worth splitting on: trend importance 0.295 and LOW
    # recall 1.000 instead of 0.009 and 0.692.
    model = DecisionTreeClassifier(
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_SEED,
    )

    model.fit(
        [vectors[index] for index in train_index],
        [labels[index] for index in train_index],
        sample_weight=[weights[index] for index in train_index],
    )

    print(
        f"\nv2 tree: depth {model.get_depth()}, "
        f"{model.get_n_leaves()} leaves"
    )

    truth = [labels[index] for index in test_index]

    v1_live = [
        predict_priority(v1_view(samples[index][0]))["priority"]
        for index in test_index
    ]

    v2_raw = [
        str(model.predict([vectors[index]])[0]) for index in test_index
    ]

    v2_live = [
        max((raw, rule_priority(samples[index][0])), key=lambda n: SEVERITY[n])
        for index, raw in zip(test_index, v2_raw)
    ]

    print(
        "\nHeld-out comparison (v2 is NOT wired in; this is what it would do)"
    )

    report("BEFORE  v1 live (model + safety floor)", truth, v1_live)
    report("AFTER   v2 model only", truth, v2_raw)
    report("AFTER   v2 + safety floor (what would ship)", truth, v2_live)

    # An under-call is a prediction below the label the scene actually carries,
    # which is what matters if the rules are ever dropped.
    def under_calls(predictions):
        return sum(
            1
            for index, priority in zip(test_index, predictions)
            if SEVERITY[priority] < SEVERITY[labels[index]]
        )

    print("\nUnder-calls over the held-out set (prediction below the label)")
    print(f"  v1 live            : {under_calls(v1_live)} of {len(test_index)}")
    print(f"  v2 model only      : {under_calls(v2_raw)} of {len(test_index)}")
    print(f"  v2 + safety floor  : {under_calls(v2_live)} of {len(test_index)}")

    print("\nAuthored scenarios, exactly as written")
    print(
        f"  {'scenario':34s} {'rule':7s} {'expert':7s} "
        f"{'v1 live':8s} {'v2 raw':7s} {'v2 live':8s}"
    )

    raised = 0
    raising_total = 0
    raising_met = 0
    missed = []

    for scenario in CRITICAL_SCENARIOS:
        features = scenario_features(scenario)
        rule = rule_priority(features)
        expert = scenario["expert_label"]
        v1 = predict_priority(v1_view(features))["priority"]
        raw = str(model.predict([[features[name] for name in FEATURE_NAMES]])[0])
        live = max((raw, rule), key=lambda name: SEVERITY[name])

        raising = SEVERITY[expert] > SEVERITY[rule]
        met = SEVERITY[live] >= SEVERITY[expert]

        if raising:
            raising_total += 1
            raising_met += int(met)

        if SEVERITY[live] > SEVERITY[v1]:
            raised += 1

        if not met:
            missed.append(scenario["name"])

        mark = ""

        if SEVERITY[live] > SEVERITY[v1]:
            mark += "  <-- raised"

        if not met:
            mark += "  <-- MISSED"

        print(
            f"  {scenario['name']:34s} {rule:7s} "
            f"{expert:7s} {v1:8s} {raw:7s} {live:8s}{mark}"
        )

    print(
        f"\n  authored raising cases met : "
        f"{raising_met}/{raising_total}"
    )
    print(
        f"  authored cases met overall : "
        f"{len(CRITICAL_SCENARIOS) - len(missed)}/{len(CRITICAL_SCENARIOS)}"
    )

    if missed:
        print(f"  still missed               : {', '.join(missed)}")

    print(f"  scenarios where v2 beats v1's answer: {raised}")

    print("\nFeature importance (v2)")
    ranked = sorted(
        zip(FEATURE_NAMES, model.feature_importances_),
        key=lambda pair: -pair[1],
    )

    for name, importance in ranked:
        if importance > 0:
            print(f"  {name:24s} {importance:.3f}")

    import joblib

    joblib.dump(model, MODEL_PATH_V2)

    print(f"\nv2 model saved to: {MODEL_PATH_V2}")
    print(
        "Live model untouched: intelligence/priority_model.py "
        "still loads priority_model.joblib"
    )


if __name__ == "__main__":
    main()
