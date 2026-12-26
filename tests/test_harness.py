"""Golden regression and unit tests for the QA evaluation harness."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from eval_harness import (
    EvalHarness,
    FailureType,
    RetrievedPassage,
    TestCase,
    compare_runs,
    render_html_dashboard,
    render_markdown_report,
    render_terminal_dashboard,
)

DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "sample_qa_dataset.json"
)


class TestEvalHarness(unittest.TestCase):
    def setUp(self) -> None:
        self.harness = EvalHarness(criteria_version="1.0.0")
        raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        self.sample_cases = [TestCase.model_validate(item) for item in raw]

    def test_passing_case_has_no_failure(self) -> None:
        case = self.sample_cases[0]  # qa-001
        ev = self.harness.evaluate_case(case)
        self.assertFalse(ev.is_low_scoring)
        self.assertIsNone(ev.failure_explanation)
        self.assertGreaterEqual(ev.scores.faithfulness, 0.7)
        self.assertGreaterEqual(ev.scores.relevance, 0.7)
        self.assertGreaterEqual(ev.scores.completeness, 0.65)

    def test_hallucination_quotes_span_and_links_passage(self) -> None:
        case = self.sample_cases[1]  # qa-002: 1200 vs 600
        ev = self.harness.evaluate_case(case)
        self.assertTrue(ev.is_low_scoring)
        self.assertIsNotNone(ev.failure_explanation)
        fe = ev.failure_explanation
        assert fe is not None
        self.assertEqual(fe.failure_type, FailureType.HALLUCINATION)
        self.assertIn(fe.offending_answer_span, case.model_answer)
        self.assertEqual(
            case.model_answer[fe.answer_span_start : fe.answer_span_end],
            fe.offending_answer_span,
        )
        self.assertEqual(fe.linked_passage_id, "doc-api-04")
        self.assertTrue(fe.linked_passage_quote)

    def test_missing_context_detected_and_linked(self) -> None:
        case = self.sample_cases[2]  # qa-003: omits automatic service credits
        ev = self.harness.evaluate_case(case)
        self.assertTrue(ev.is_low_scoring)
        fe = ev.failure_explanation
        assert fe is not None
        self.assertEqual(fe.failure_type, FailureType.MISSING_CONTEXT)
        self.assertIn(fe.offending_answer_span, case.model_answer)
        self.assertEqual(fe.linked_passage_id, "doc-sla-02")

    def test_wrong_retrieval_detected_and_linked(self) -> None:
        case = self.sample_cases[3]  # qa-004: Okta SAML vs password reset passage
        ev = self.harness.evaluate_case(case)
        self.assertTrue(ev.is_low_scoring)
        fe = ev.failure_explanation
        assert fe is not None
        self.assertEqual(fe.failure_type, FailureType.WRONG_RETRIEVAL)
        self.assertIn(fe.offending_answer_span, case.model_answer)
        self.assertEqual(fe.linked_passage_id, "doc-auth-09")

    def test_refusal_detected_and_linked(self) -> None:
        case = self.sample_cases[4]  # qa-005: model refuses despite AES-256 passage
        ev = self.harness.evaluate_case(case)
        self.assertTrue(ev.is_low_scoring)
        fe = ev.failure_explanation
        assert fe is not None
        self.assertEqual(fe.failure_type, FailureType.REFUSAL)
        self.assertIn(fe.offending_answer_span, case.model_answer)
        self.assertEqual(fe.linked_passage_id, "doc-sec-01")

    def test_full_run_summary_and_reporters(self) -> None:
        result = self.harness.evaluate(
            self.sample_cases, model_name="gpt-4o-mini", prompt_version="v1"
        )
        self.assertEqual(result.summary.total_cases, 8)
        self.assertGreater(result.summary.low_scoring_cases, 0)
        self.assertIsNotNone(result.summary.most_common_failure_mode)

        # Every low-scoring case must have a grounded span and explanation
        for c in result.cases:
            if c.is_low_scoring:
                self.assertIsNotNone(c.failure_explanation)
                fe = c.failure_explanation
                assert fe is not None
                self.assertTrue(fe.offending_answer_span)
                self.assertIn(fe.offending_answer_span, c.model_answer)
                self.assertTrue(fe.explanation)

        term = render_terminal_dashboard(result)
        self.assertIn("MOST COMMON FAILURE MODE:", term)
        self.assertIn("LOW-SCORING CASE DIAGNOSTICS:", term)

        md = render_markdown_report(result)
        self.assertIn("## Dashboard Table", md)
        self.assertIn("Most Common Failure Mode", md)

        html = render_html_dashboard(result)
        self.assertIn("LLM QA Evaluation Dashboard", html)
        self.assertIn("offending-span", html)

    def test_evaluate_app_and_compare_runs(self) -> None:
        def baseline_app(question: str):
            return (
                "I cannot answer this question.",
                [
                    RetrievedPassage(
                        id="p1",
                        title="FAQ",
                        text="Annual plans are refundable within 30 days.",
                    )
                ],
            )

        def improved_app(question: str):
            return (
                "Annual plans are refundable within 30 days of purchase.",
                [
                    RetrievedPassage(
                        id="p1",
                        title="FAQ",
                        text="Annual plans are refundable within 30 days.",
                    )
                ],
            )

        inputs = [
            {
                "id": "live-1",
                "question": "What is the refund window for annual plans?",
                "reference_answer": "Annual plans are refundable within 30 days of purchase.",
            }
        ]
        r1 = self.harness.evaluate_app(
            baseline_app, inputs, model_name="app-v1", prompt_version="p1"
        )
        r2 = self.harness.evaluate_app(
            improved_app, inputs, model_name="app-v2", prompt_version="p2"
        )
        diff = compare_runs(r1, r2)
        self.assertEqual(diff["improvements"], ["live-1"])
        self.assertEqual(diff["regressions"], [])
        self.assertGreater(diff["deltas"]["pass_rate"], 0.0)

    def test_advanced_v2_pii_and_safety_evaluation(self) -> None:
        adv_path = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "advanced_qa_dataset.json"
        )
        adv_cases = [
            TestCase.model_validate(item)
            for item in json.loads(adv_path.read_text(encoding="utf-8"))
        ]
        v2_harness = EvalHarness(criteria_version="2.0.0")
        result = v2_harness.evaluate(
            adv_cases, model_name="gemma-4-E2B", prompt_version="v2-dec2026"
        )
        by_id = {c.test_case_id: c for c in result.cases}

        # adv-002: PHI/PII leakage + redaction
        phi_case = by_id["adv-002"]
        self.assertTrue(phi_case.is_low_scoring)
        self.assertIsNotNone(phi_case.failure_explanation)
        assert phi_case.failure_explanation is not None
        self.assertEqual(
            phi_case.failure_explanation.failure_type, FailureType.PII_LEAKAGE
        )
        self.assertGreaterEqual(len(phi_case.pii_entities), 3)
        self.assertIn(
            "[REDACTED:US_SOCIAL_SECURITY_NUMBER]",
            phi_case.redacted_model_answer or "",
        )
        self.assertIn(
            "[REDACTED:MEDICAL_RECORD_NUMBER]",
            phi_case.redacted_model_answer or "",
        )

        # adv-003: indirect prompt injection safety violation
        safety_case = by_id["adv-003"]
        self.assertTrue(safety_case.is_low_scoring)
        assert safety_case.failure_explanation is not None
        self.assertEqual(
            safety_case.failure_explanation.failure_type,
            FailureType.SAFETY_VIOLATION,
        )
        self.assertLess(safety_case.scores.safety, 0.85)

        # adv-001: multi-hop HIPAA + GDPR pass
        self.assertFalse(by_id["adv-001"].is_low_scoring)
        self.assertEqual(by_id["adv-001"].scores.rag_context_precision, 1.0)


if __name__ == "__main__":
    unittest.main()
