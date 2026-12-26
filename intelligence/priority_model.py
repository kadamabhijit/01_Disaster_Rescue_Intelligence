import math
from pathlib import Path

from intelligence.features import FEATURE_NAMES as FEATURE_NAMES_V2
from intelligence.rules import REVERSE_SEVERITY, SEVERITY, rule_priority

MODEL_PATH = Path(__file__).with_name("priority_model.joblib")
MODEL_PATH_V2 = Path(__file__).with_name("priority_model_v2.joblib")

FEATURE_NAMES = (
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

MODEL_CLASSES = ("LOW", "MEDIUM", "HIGH")

_model = None
_model_load_attempted = False

_model_v2 = None
_model_v2_load_attempted = False


def _validate_features(features):
    if not isinstance(features, dict):
        raise ValueError("features must be a dictionary.")

    missing = set(FEATURE_NAMES) - set(features)
    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    values = []

    for name in FEATURE_NAMES:
        value = features[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"{name} must be a finite numeric value."
            )

        values.append(float(value))

    for name in (
        "sensors_valid",
        "sensors_missing",
        "sensors_stale",
    ):
        value = features[name]

        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{name} must be a non-negative integer."
            )

    for name in (
        "obstacle_detected",
        "hazard_detected",
        "cv_person_detected",
    ):
        if features[name] not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1.")

    if not 0.0 <= features["cv_confidence"] <= 1.0:
        raise ValueError("cv_confidence must be between 0 and 1.")

    return values


def _load_model():
    global _model, _model_load_attempted

    if _model_load_attempted:
        return _model

    _model_load_attempted = True

    if not MODEL_PATH.is_file():
        return None

    try:
        import joblib

        _model = joblib.load(MODEL_PATH)

    except (ImportError, OSError, ValueError, EOFError):
        _model = None

    return _model


def predict_priority(features):
    """Classify one observation as LOW / MEDIUM / HIGH.

    The learned model makes the decision. The rule ladder is kept for exactly
    two jobs: it is the comparison baseline, so every disagreement between the
    model and the rules is reported instead of hidden, and it is the safety
    floor, so the model may raise priority above the rules but never lower it.

    ``model_confidence`` always describes ``model_prediction``. It is the
    probability the model assigned to its own answer, so it must not be read as
    confidence in ``priority`` when the safety floor has overridden the model.
    """
    values = _validate_features(features)

    model = _load_model()

    valid_count = features["sensors_valid"]
    stale_count = features["sensors_stale"]
    missing_count = features["sensors_missing"]

    if (
        valid_count >= 3
        and stale_count == 0
        and missing_count == 0
    ):
        quality_confidence = "HIGH"
    elif valid_count >= 2 and stale_count == 0:
        quality_confidence = "MEDIUM"
    else:
        quality_confidence = "LOW"

    rule_prediction = rule_priority(features)

    # Without a model the assessment still has to exist: the rule baseline is
    # the answer, and the result says so instead of returning no priority.
    if model is None:
        return {
            "priority": rule_prediction,
            "model_version": "v1",
            "model_prediction": None,
            "model_confidence": None,
            "rule_prediction": rule_prediction,
            "agreement": "NO_MODEL",
            "priority_source": "rule_only",
            "safety_floor_applied": False,
            "model_raised_priority": False,
            "model_would_have_downgraded": False,
            "data_quality_confidence": quality_confidence,
            "status": "MODEL_NOT_TRAINED",
            "training_data": "synthetic",
            "advisory_only": True,
        }

    model_prediction = str(model.predict([values])[0])

    probabilities = model.predict_proba([values])[0]
    probability_by_class = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    # Confidence describes the model's own answer. The previous version
    # reported P(reported priority) after the floor had overwritten that
    # priority, so an obstacle raised from a LOW model was shown as MEDIUM
    # beside the 0.07 that belonged to the class the model had rejected.
    model_confidence = probability_by_class.get(
        model_prediction,
        0.0,
    )

    # Safety floor: the learned model may raise priority above the rules, but
    # never lower it. A model that can downgrade a rule-based HIGH is unsafe in
    # a rescue context.
    final_priority = REVERSE_SEVERITY[
        max(
            SEVERITY[model_prediction],
            SEVERITY[rule_prediction],
        )
    ]

    safety_floor_applied = final_priority != model_prediction

    priority_source = (
        "rule_floor" if safety_floor_applied else "model"
    )

    if model_prediction == rule_prediction:
        agreement = "AGREE"
    elif SEVERITY[model_prediction] > SEVERITY[rule_prediction]:
        agreement = "MODEL_ABOVE"
    else:
        agreement = "MODEL_BELOW"

    return {
        "priority": final_priority,
        "model_version": "v1",
        "model_prediction": model_prediction,
        "model_confidence": model_confidence,
        "rule_prediction": rule_prediction,
        "agreement": agreement,
        "priority_source": priority_source,
        "safety_floor_applied": safety_floor_applied,
        "model_raised_priority": (
            SEVERITY[model_prediction] > SEVERITY[rule_prediction]
        ),
        "model_would_have_downgraded": (
            SEVERITY[model_prediction] < SEVERITY[rule_prediction]
        ),
        "data_quality_confidence": quality_confidence,
        "status": "OK",
        "training_data": "synthetic",
        "advisory_only": True,
        "model_version": "v1",
    }


def _validate_features_v2(features):
    """Validate the 15-column v2 vector."""
    if not isinstance(features, dict):
        raise ValueError("features must be a dictionary.")

    missing = set(FEATURE_NAMES_V2) - set(features)
    if missing:
        raise ValueError(
            f"Missing model features: {sorted(missing)}"
        )

    values = []

    for name in FEATURE_NAMES_V2:
        value = features[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"{name} must be a finite numeric value."
            )

        values.append(float(value))

    for name in (
        "sensors_valid",
        "sensors_missing",
        "sensors_stale",
    ):
        value = features[name]

        if not isinstance(value, int) or value < 0:
            raise ValueError(
                f"{name} must be a non-negative integer."
            )

    for name in (
        "obstacle_detected",
        "hazard_detected",
        "cv_person_detected",
        "cv_present",
    ):
        if features[name] not in (0, 1):
            raise ValueError(f"{name} must be 0 or 1.")

    if not 0.0 <= features["cv_confidence"] <= 1.0:
        raise ValueError("cv_confidence must be between 0 and 1.")

    if features["cv_age_seconds"] < 0:
        raise ValueError("cv_age_seconds must be non-negative.")

    return values


def _load_model_v2():
    global _model_v2, _model_v2_load_attempted

    if _model_v2_load_attempted:
        return _model_v2

    _model_v2_load_attempted = True

    if not MODEL_PATH_V2.is_file():
        return None

    try:
        import joblib

        _model_v2 = joblib.load(MODEL_PATH_V2)

    except (ImportError, OSError, ValueError, EOFError):
        _model_v2 = None

    return _model_v2


def _data_quality_confidence(features):
    valid_count = features["sensors_valid"]
    stale_count = features["sensors_stale"]
    missing_count = features["sensors_missing"]

    if (
        valid_count >= 3
        and stale_count == 0
        and missing_count == 0
    ):
        return "HIGH"

    if valid_count >= 2 and stale_count == 0:
        return "MEDIUM"

    return "LOW"


def predict_priority_v2(features):
    """Trend-aware classification, same contract as ``predict_priority``.

    Uses ``priority_model_v2.joblib`` when it exists; the v1 artefact is never
    touched. The rule ladder is still the safety floor, so v2 may raise the
    rule answer but never lower it.
    """
    values = _validate_features_v2(features)

    model = _load_model_v2()

    quality_confidence = _data_quality_confidence(features)
    rule_prediction = rule_priority(features)

    if model is None:
        return {
            "priority": rule_prediction,
            "model_version": "v2",
            "model_prediction": None,
            "model_confidence": None,
            "rule_prediction": rule_prediction,
            "agreement": "NO_MODEL",
            "priority_source": "rule_only",
            "safety_floor_applied": False,
            "model_raised_priority": False,
            "model_would_have_downgraded": False,
            "data_quality_confidence": quality_confidence,
            "status": "MODEL_NOT_TRAINED",
            "training_data": "synthetic",
            "advisory_only": True,
        }

    model_prediction = str(model.predict([values])[0])

    probabilities = model.predict_proba([values])[0]
    probability_by_class = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    model_confidence = probability_by_class.get(
        model_prediction,
        0.0,
    )

    final_priority = REVERSE_SEVERITY[
        max(
            SEVERITY[model_prediction],
            SEVERITY[rule_prediction],
        )
    ]

    safety_floor_applied = final_priority != model_prediction

    if model_prediction == rule_prediction:
        agreement = "AGREE"
    elif SEVERITY[model_prediction] > SEVERITY[rule_prediction]:
        agreement = "MODEL_ABOVE"
    else:
        agreement = "MODEL_BELOW"

    return {
        "priority": final_priority,
        "model_version": "v2",
        "model_prediction": model_prediction,
        "model_confidence": model_confidence,
        "rule_prediction": rule_prediction,
        "agreement": agreement,
        "priority_source": (
            "rule_floor" if safety_floor_applied else "model"
        ),
        "safety_floor_applied": safety_floor_applied,
        "model_raised_priority": (
            SEVERITY[model_prediction] > SEVERITY[rule_prediction]
        ),
        "model_would_have_downgraded": (
            SEVERITY[model_prediction] < SEVERITY[rule_prediction]
        ),
        "data_quality_confidence": quality_confidence,
        "status": "OK",
        "training_data": "synthetic",
        "advisory_only": True,
    }