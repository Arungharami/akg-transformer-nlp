import unittest

import numpy as np

from src.adaptive.router import calibrated_confidence_cascade, confidence_cascade, robustness_aware_route
from src.calibration.calibration import fit_temperature, temperature_scale
from src.evaluation.metrics import calibration_metrics, classification_metrics


class TestCalibration(unittest.TestCase):
    def test_temperature_fits_and_probability_rows_sum_one(self):
        logits = np.array([[2.0, 0.0], [0.2, 1.5], [-1.0, 1.0]])
        temperature = fit_temperature(logits, ["a", "b", "b"], ["a", "b"])
        probabilities = temperature_scale(logits, temperature)
        self.assertGreater(temperature, 0)
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(3), atol=1e-8)

    def test_calibration_metrics(self):
        probabilities = np.array([[0.8, 0.2], [0.1, 0.9], [0.4, 0.6]])
        metrics = calibration_metrics(["a", "b", "b"], probabilities, ["a", "b"])
        self.assertIn("ece", metrics)
        self.assertIn("brier", metrics)
        self.assertGreaterEqual(metrics["ece"], 0)


class TestRouting(unittest.TestCase):
    def test_confidence_accept_and_escalate(self):
        accepted = confidence_cascade(0.9, 0.8)
        escalated = confidence_cascade(0.7, 0.8)
        self.assertTrue(accepted.accepted_lightweight)
        self.assertEqual(escalated.selected_model, "strong")

    def test_robustness_route_abstains_on_resource_shortfall(self):
        decision = robustness_aware_route(0.95, 0.9, 0.8, 0.5, False)
        self.assertTrue(decision.abstained)

    def test_calibrated_accept(self):
        decision = calibrated_confidence_cascade(0.85, 0.8, True)
        self.assertTrue(decision.accepted_lightweight)


class TestClassificationMetrics(unittest.TestCase):
    def test_metrics_keys(self):
        metrics = classification_metrics(["a", "a", "b"], ["a", "b", "b"])
        self.assertEqual(set(metrics), {"accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"})


if __name__ == "__main__":
    unittest.main()
