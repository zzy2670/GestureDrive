import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_metrics_and_arbitration import arbitrate, verify_arbitration, verify_metrics


class GestureControlTest(unittest.TestCase):
    def test_votes_and_native_mapping(self):
        verify_arbitration()

    def test_invalid_votes(self):
        for value in (-1, 6, 1.0, "2", True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                arbitrate([5, value])

    def test_frozen_campaign(self):
        verify_metrics()
