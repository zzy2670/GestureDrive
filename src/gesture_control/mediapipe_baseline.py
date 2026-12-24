"""Optional landmark comparator for GestureDrive.

MediaPipe supplies 21 image landmarks per hand. The default geometric rules
return controller IDs directly. For comparison, a fitted six-class MLP
pipeline can score the original flattened coordinates including its own
feature transform. The ResNet benchmark excludes both landmark classifiers.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .arbitration import arbitrate, to_wire


class HandFeatureTransformer:
    """Transform N × 63 landmark matrices while retaining thumb orientation."""

    def __init__(self, mode="raw"):
        self.mode = mode

    def fit(self, X, y=None):
        self._validate(X)
        return self

    def _validate(self, X):
        if self.mode not in ("raw", "wrist", "wrist_scale"):
            raise ValueError(f"Unknown feature mode: {self.mode}")
        values = np.asarray(X, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 63 or not np.isfinite(values).all():
            raise ValueError("Expected a finite N × 63 landmark matrix")
        return values

    def transform(self, X):
        values = self._validate(X).copy()
        if self.mode != "raw":
            hand = values.reshape(-1, 21, 3)
            hand -= hand[:, :1].copy()
            if self.mode == "wrist_scale":
                palm = np.linalg.norm(hand[:, [5, 9, 17]], axis=2).mean(axis=1)
                hand /= np.maximum(palm, 1e-6)[:, None, None]
        return values


def classify_landmarks(points):
    """Map a 21 × 3 hand to a wire ID using finger reach and thumb direction."""
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("Expected 21 finite xyz landmarks")
    lengths = np.linalg.norm(p - p[0], axis=1)
    palm = lengths[[5, 9, 17]].mean()
    if palm < 1e-6:
        return 0
    # Compare each fingertip with the proximal joint along the same digit.
    # Distances from the wrist also work for inverted hands.
    tips = np.array([8, 12, 16, 20])
    reach = (lengths[tips] - lengths[tips - 2]) / palm
    extended = reach > 0.15
    if extended.all():
        return 2
    if extended[:2].all() and (reach[2:] < 0).all():
        return 1
    if (reach >= 0).any():
        return 0
    dx, dy, dz = (p[4] - p[2]) / palm
    if abs(dy) > max(0.4, np.hypot(dx, dz)) and lengths[4] > lengths[3]:
        return 3 if dy < 0 else 4
    return 5 if lengths[4] <= 1.25 * palm else 0


def _score(points, classifier, threshold):
    if classifier is None:
        return classify_landmarks(points), None
    scores = np.asarray(classifier.predict_proba(points.reshape(1, 63)), dtype=float)
    if scores.shape != (1, 6) or not np.isfinite(scores).all() or (
        (scores < 0).any() or (scores > 1).any() or not np.isclose(scores.sum(), 1)
    ):
        raise ValueError("Expected six class probabilities")
    winner = int(scores.argmax())
    prob = float(scores[0, winner])
    return (to_wire(winner) if prob >= threshold else 0), prob


class MediaPipeRecognizer:
    """Detect up to two hands per view, retrying on four overlapping crops.

    Supply a local hand_landmarker.task file and install mediapipe for RGB
    input. With an optional fitted classifier, use the native class order
    [other, forward, palm, fist, thumb up, thumb down]. The archived pipelines
    used wrist features at 0.77 for A and wrist_scale at 0.87 for B.
    """

    def __init__(self, task_path, *, classifier=None, threshold=0.87):
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")
        if classifier is not None and not np.array_equal(classifier.classes_, np.arange(6)):
            raise ValueError("Expected native classes 0 through 5")
        self.classifier = classifier
        self.threshold = threshold
        task = Path(task_path).expanduser()
        if not task.is_file():
            raise FileNotFoundError(task)
        import mediapipe as mp

        self._mp = mp
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=task.read_bytes()),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.30,
            min_hand_presence_confidence=0.30,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _detect(self, rgb):
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(rgb))
        for hand in self.detector.detect(image).hand_landmarks:
            points = np.array([[p.x, p.y, p.z] for p in hand], dtype=float)
            if points.shape == (21, 3) and np.isfinite(points).all():
                yield points

    def _tiles(self, rgb):
        h, w = rgb.shape[:2]
        ch, cw = round(h * 0.75), round(w * 0.75)
        for y in (0, h - ch):
            for x in (0, w - cw):
                for points in self._detect(rgb[y:y + ch, x:x + cw]):
                    # MediaPipe depth uses the same scale as horizontal position.
                    yield (points * [cw, ch, cw] + [x, y, 0]) / [w, h, w]

    def predict_rgb(self, rgb):
        """Return the arbitrated command and per-hand votes for an RGB frame."""
        if self.detector is None:
            raise RuntimeError("Recognizer is closed")
        if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3
                or not rgb.size or rgb.dtype != np.uint8):
            raise ValueError("Expected a nonempty uint8 RGB image")
        full = list(self._detect(rgb))
        candidates = []
        for points in full or self._tiles(rgb):
            wire, confidence = _score(points, self.classifier, self.threshold)
            candidates.append({"command_id": wire, "confidence": confidence,
                               "center": points[:, :2].mean(axis=0).tolist()})
        if not full:
            # Keep the highest scoring instance of each hand in overlapping crops.
            candidates.sort(key=lambda item: item["confidence"] or 0, reverse=True)
            distinct = []
            for hand in candidates:
                center = np.asarray(hand["center"])
                if all(np.linalg.norm(center - prev["center"]) >= 0.11 for prev in distinct):
                    distinct.append(hand)
            candidates = distinct
        return {"command_id": arbitrate(h["command_id"] for h in candidates),
                "hands": candidates, "fallback": not full}

    def predict_path(self, path):
        with Image.open(path) as image:
            return self.predict_rgb(np.asarray(image.convert("RGB")))
