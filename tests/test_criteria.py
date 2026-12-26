"""Tests for versioned scoring criteria validation, hashing, and behavior."""

from __future__ import annotations

import unittest
from pydantic import ValidationError

from eval_harness.criteria import CriteriaRegistry, ScoringCriteria, load_criteria


class TestScoringCriteria(unittest.TestCase):
    def test_registry_lists_and_loads_versions(self) -> None:
        registry = CriteriaRegistry()
        versions = registry.list_versions()
        self.assertIn("1.0.0", versions)
        self.assertIn("1.1.0", versions)

        c1 = load_criteria("1.0.0")
        c2 = load_criteria("1.1.0")
        self.assertEqual(c1.version, "1.0.0")
        self.assertEqual(c2.version, "1.1.0")
        self.assertNotEqual(c1.content_hash(), c2.content_hash())
        self.assertEqual(c1.content_hash(), load_criteria("1.0.0").content_hash())

    def test_invalid_weights_rejected(self) -> None:
        c = load_criteria("1.0.0")
        bad = c.model_dump()
        bad["weights"] = {"faithfulness": 0.5, "relevance": 0.5, "completeness": 0.5}
        with self.assertRaises(ValidationError):
            ScoringCriteria.model_validate(bad)

    def test_invalid_version_rejected(self) -> None:
        c = load_criteria("1.0.0")
        bad = c.model_dump()
        bad["version"] = "v1"
        with self.assertRaises(ValidationError):
            ScoringCriteria.model_validate(bad)

    def test_version_strictness_difference(self) -> None:
        c10 = load_criteria("1.0.0")
        c11 = load_criteria("1.1.0")

        # Borderline faithfulness=0.72, relevance=0.80, completeness=0.75
        overall_10 = c10.compute_overall(0.72, 0.80, 0.75)
        overall_11 = c11.compute_overall(0.72, 0.80, 0.75)

        self.assertEqual(c10.low_scoring_metrics(0.72, 0.80, 0.75, overall_10), [])
        self.assertIn(
            "faithfulness",
            c11.low_scoring_metrics(0.72, 0.80, 0.75, overall_11),
        )


if __name__ == "__main__":
    unittest.main()
