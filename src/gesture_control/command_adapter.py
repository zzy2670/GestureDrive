"""Convert native checkpoint predictions to the controller's integer commands."""
import math

from .arbitration import arbitrate, to_wire


def finite_score(value):
    score = float(value)
    if isinstance(value, bool) or not 0 <= score <= 1:
        raise ValueError("Probability must be finite and within [0, 1]")
    return score


def details_to_record(details, source, capture_time, inference_ms):
    """Check votes before sending them. Keep acquisition time for ROS age checks."""
    command = to_wire(details["prediction"])
    thresholds = details["thresholds"]
    classifier = finite_score(thresholds["classifier"])
    detector = finite_score(thresholds["detector"])
    votes = []
    confidence = 0.0
    for hand in details["hands"]:
        vote = to_wire(hand["label"])
        score = finite_score(hand["confidence"])
        detection = finite_score(hand["detector_score"])
        if hand["accepted"] is True:
            if score < classifier or detection < detector:
                raise ValueError("Accepted hand violates model thresholds")
            votes.append(vote)
            if command and vote == command:
                confidence = max(confidence, score)
    if command != arbitrate(votes) or command != details["wire"]:
        raise ValueError("Command disagrees with hand votes")
    if not math.isfinite(capture_time) or not math.isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("Invalid timing")
    return dict(command=command, accepted=bool(command), confidence=confidence,
                timestamp=capture_time, inference_ms=inference_ms, source=str(source))
