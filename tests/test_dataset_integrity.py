import unittest

import pandas as pd

from src.datasets.split_integrity import duplicate_text_count, exact_overlap, fingerprint, stratified_partition


class TestDatasetIntegrity(unittest.TestCase):
    def test_stratified_partition_and_overlap(self):
        frame = pd.DataFrame({
            "text": [f"text {i}" for i in range(40)],
            "label": ["a"] * 20 + ["b"] * 20,
        })
        remainder, calibration = stratified_partition(frame, 0.25, seed=42)
        self.assertEqual(len(remainder), 30)
        self.assertEqual(len(calibration), 10)
        self.assertEqual(exact_overlap(remainder["text"], calibration["text"]), 0)

    def test_duplicate_and_fingerprint(self):
        frame = pd.DataFrame({"text": ["same", "same", "different"], "label": ["a", "a", "b"]})
        self.assertEqual(duplicate_text_count(frame), 1)
        self.assertEqual(fingerprint(frame), fingerprint(frame))


if __name__ == "__main__":
    unittest.main()
