import unittest

from src.robustness.perturbations import SEVERITIES, perturb


class TestPerturbations(unittest.TestCase):
    def test_determinism(self):
        first = perturb("Deterministic text", "character_substitution", 0.10, 7)
        second = perturb("Deterministic text", "character_substitution", 0.10, 7)
        self.assertEqual(first, second)

    def test_severity_zero_is_identity(self):
        for name in ("character_substitution", "character_deletion", "adjacent_swap", "capitalization", "extra_whitespace", "truncation"):
            transformed, actual = perturb("unchanged", name, 0.0, 1)
            self.assertEqual(transformed, "unchanged")
            self.assertEqual(actual, 0.0)

    def test_invalid_severity(self):
        with self.assertRaises(ValueError):
            perturb("text", "truncation", 0.07, 1)

    def test_public_severity_levels(self):
        self.assertEqual(SEVERITIES, (0.0, 0.05, 0.10, 0.15, 0.20, 0.30))


if __name__ == "__main__":
    unittest.main()
