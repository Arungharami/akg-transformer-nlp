import unittest
import pandas as pd
from src.baselines.tfidf_baseline import evaluate


class TestBaseline(unittest.TestCase):
    def test_two_classes(self):
        frame = pd.DataFrame({
            "text": [f"alpha happy {i}" for i in range(20)] + [f"beta unhappy {i}" for i in range(20)],
            "label": ["pos"] * 20 + ["neg"] * 20,
        })
        result = evaluate(frame, seed=42)
        self.assertIn("macro_f1", result)
        self.assertEqual(result["train_examples"] + result["test_examples"], 40)

    def test_missing_columns(self):
        with self.assertRaises(ValueError):
            evaluate(pd.DataFrame({"wrong": ["a", "b"]}))


if __name__ == "__main__":
    unittest.main()
