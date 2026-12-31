import unittest

from src.evaluation.result_schema import base_record, validate_result


class TestResultSchema(unittest.TestCase):
    def test_valid_record(self):
        record = base_record("pilot-1", "synthetic", "synthetic", "tfidf", {"accuracy": 1.0}, {"source": "smoke"})
        validate_result(record)
        self.assertEqual(record["status"], "synthetic")

    def test_missing_field(self):
        with self.assertRaises(ValueError):
            validate_result({"schema_version": "1.0"})

    def test_invalid_status(self):
        with self.assertRaises(ValueError):
            base_record("x", "published-fiction", "d", "m", {}, {})


if __name__ == "__main__":
    unittest.main()
