"""Offline landmark tests using synthetic hands and an injected detector."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gesture_control.mediapipe_baseline import (
    HandFeatureTransformer, MediaPipeRecognizer, classify_landmarks,
)


def hand(extended=(), thumb=0):
    p = np.zeros((21, 3))
    for joint in (5, 9, 13, 17):
        p[joint:joint + 4, 1] = [-1, -1.3, -1.4, -2 if joint in extended else -0.8]
    p[2:5, 1] = [0, thumb / 2, thumb]
    return p * 0.1 + 0.5


def recognizer(*frames, classifier=None):
    model = MediaPipeRecognizer.__new__(MediaPipeRecognizer)
    model.detector = Mock()
    model._detect = Mock(side_effect=frames)
    model.classifier = classifier
    model.threshold = 0.87
    return model


class LandmarkTest(unittest.TestCase):
    rgb = np.zeros((80, 100, 3), np.uint8)

    def test_geometry(self):
        forward = hand([5, 9])
        for points, command in [
            (hand([5]), 0), (forward, 1), (1 - forward, 1),
            (hand([5, 9, 13, 17]), 2), (hand(thumb=-1.6), 3),
            (hand(thumb=1.6), 4), (hand(), 5), (np.zeros((21, 3)), 0),
        ]:
            self.assertEqual(classify_landmarks(points), command)

    def test_feature_transform(self):
        p = hand([5, 9]).reshape(1, 63)
        x = np.vstack([p, p * 3 + 4])
        np.testing.assert_equal(HandFeatureTransformer().transform(x), x)
        wrist = HandFeatureTransformer("wrist").transform(x)
        np.testing.assert_equal(wrist[:, :3], 0)
        np.testing.assert_allclose(wrist[1], 3 * wrist[0])
        scaled = HandFeatureTransformer("wrist_scale").fit(x).transform(x)
        np.testing.assert_allclose(scaled[0], scaled[1])

    def test_invalid_input(self):
        for p in [np.zeros((20, 3)), np.full((21, 3), np.nan)]:
            with self.assertRaises(ValueError):
                classify_landmarks(p)
            with self.assertRaises(ValueError):
                HandFeatureTransformer().transform(p.reshape(1, -1))
        with self.assertRaises(ValueError):
            recognizer().predict_rgb(self.rgb.astype(float))

    def test_conflict_and_stop(self):
        for other, command in [(hand(), 5), (hand([5, 9, 13, 17]), 0)]:
            with recognizer([hand([5, 9]), other]) as model:
                output = model.predict_rgb(self.rgb)
                self.assertEqual(output["command_id"], command)
                self.assertFalse(output["fallback"])
                model._detect.assert_called_once()
            with self.assertRaises(RuntimeError):
                model.predict_rgb(self.rgb)

    def test_fallback(self):
        left = hand([5, 9])
        right = left - [1 / 3, 0, 0]
        model = recognizer([], [left], [right], [], [])
        result = model.predict_rgb(self.rgb)
        self.assertTrue(result["fallback"])
        self.assertEqual(result["command_id"], 1)
        self.assertEqual(len(result["hands"]), 1)
        self.assertEqual(model._detect.call_count, 5)
        empty = recognizer([], [], [], [], []).predict_rgb(self.rgb)
        self.assertEqual(empty["command_id"], 0)

    def test_pipeline_threshold_and_native_fist(self):
        classifier = Mock()
        for prob, command in [(0.869, 0), (0.87, 5)]:
            classifier.predict_proba.return_value = [[1 - prob, 0, 0, prob, 0, 0]]
            model = recognizer([hand()], classifier=classifier)
            result = model.predict_rgb(self.rgb)
            self.assertEqual(result["command_id"], command)
            self.assertEqual(result["hands"][0]["confidence"], prob)

    def test_invalid_pipeline_output(self):
        classifier = Mock()
        for scores in [[[1]], [[0] * 6], [[np.nan] * 6]]:
            classifier.predict_proba.return_value = scores
            model = recognizer([hand()], classifier=classifier)
            with self.assertRaises(ValueError):
                model.predict_rgb(self.rgb)
