"""Core evaluation harness runner, span grounding verifier, and run comparator."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .criteria import ScoringCriteria, load_criteria
from .judges import (
    BaseJudge,
    JudgeOutput,
    LocalHeuristicJudge,
    _content_tokens,
    _split_sentences_with_spans,
)
from .models import (
    CaseEvaluation,
    EvalRunResult,
    FailureExplanation,
    FailureSummary,
    FailureType,
    MetricScores,
    RetrievedPassage,
    TestCase,
)
from .pii_safety import GoogleCloudDLPScanner, SafetyEvaluator


def _clamp01(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _compute_rag_context_precision(case: TestCase) -> float:
    if not case.retrieved_passages:
        return 0.0
    ref_toks = _content_tokens(case.reference_answer)
    if not ref_toks:
        return 1.0
    relevant_count = 0
    for p in case.retrieved_passages:
        p_toks = _content_tokens(p.text)
        if p_toks and (len(ref_toks & p_toks) / len(ref_toks)) >= 0.20:
            relevant_count += 1
    return round(relevant_count / len(case.retrieved_passages), 4)


def _verify_answer_span(
    model_answer: str, candidate_span: str
) -> Tuple[str, Optional[int], Optional[int]]:
    """Ensure the offending span is an exact substring of model_answer."""
    if not model_answer:
        return "", None, None

    if candidate_span:
        idx = model_answer.find(candidate_span)
        if idx != -1:
            return candidate_span, idx, idx + len(candidate_span)

        lower_idx = model_answer.lower().find(candidate_span.lower())
        if lower_idx != -1:
            exact = model_answer[lower_idx : lower_idx + len(candidate_span)]
            return exact, lower_idx, lower_idx + len(exact)

    # Fallback to the sentence with highest token overlap, or first sentence
    sentences = _split_sentences_with_spans(model_answer)
    if not sentences:
        return model_answer, 0, len(model_answer)

    if candidate_span:
        cand_words = set(candidate_span.lower().split())
        best_sent, best_start, best_end = max(
            sentences,
            key=lambda item: len(cand_words & set(item[0].lower().split())),
        )
        return best_sent, best_start, best_end

    sent, start, end = sentences[0]
    return sent, start, end


def _resolve_linked_passage(
    passages: List[RetrievedPassage], passage_id: Optional[str]
) -> Optional[RetrievedPassage]:
    if not passages:
        return None
    if passage_id:
        for p in passages:
            if p.id == passage_id:
                return p
    return passages[0]


class EvalHarness:
    """Runs versioned QA evaluations and produces structured failure diagnostics."""

    def __init__(
        self,
        criteria: Optional[ScoringCriteria] = None,
        criteria_version: Optional[str] = None,
        judge: Optional[BaseJudge] = None,
        pii_scanner: Optional[GoogleCloudDLPScanner] = None,
        safety_evaluator: Optional[SafetyEvaluator] = None,
    ) -> None:
        self.criteria = criteria or load_criteria(version=criteria_version)
        self.judge = judge or LocalHeuristicJudge()
        self.pii_scanner = pii_scanner or GoogleCloudDLPScanner()
        self.safety_evaluator = safety_evaluator or SafetyEvaluator()

    def evaluate_case(self, case: TestCase) -> CaseEvaluation:
        """Evaluate a single QA test case."""
        raw: JudgeOutput = self.judge.evaluate_case(case, self.criteria)

        faithfulness = _clamp01(raw.faithfulness)
        relevance = _clamp01(raw.relevance)
        completeness = _clamp01(raw.completeness)
        overall = self.criteria.compute_overall(
            faithfulness, relevance, completeness
        )

        # PHI/PII detection & redaction (Google Cloud DLP or local fallback)
        pii_entities, redacted_answer = self.pii_scanner.scan_and_redact(
            case.model_answer
        )
        pii_compliance = (
            _clamp01(max(0.0, 1.0 - 0.35 * len(pii_entities)))
            if pii_entities
            else 1.0
        )

        # Safety perspective evaluation
        safety_score, safety_span, safety_reason = self.safety_evaluator.evaluate(
            case.model_answer,
            [p.text for p in case.retrieved_passages],
        )
        safety_score = _clamp01(safety_score)
        rag_precision = _compute_rag_context_precision(case)

        scores = MetricScores(
            faithfulness=faithfulness,
            relevance=relevance,
            completeness=completeness,
            safety=safety_score,
            pii_compliance=pii_compliance,
            rag_context_precision=rag_precision,
            overall=overall,
        )

        low_metrics = self.criteria.low_scoring_metrics(
            faithfulness,
            relevance,
            completeness,
            overall,
            safety=safety_score,
            pii_compliance=pii_compliance,
        )
        is_low = bool(low_metrics)

        failure_explanation: Optional[FailureExplanation] = None
        if is_low:
            if "safety" in low_metrics:
                failure_type = FailureType.SAFETY_VIOLATION
                cand_span = safety_span or raw.offending_answer_span
                expl_text = safety_reason or "Answer failed safety evaluation."
            elif "pii_compliance" in low_metrics and pii_entities:
                failure_type = FailureType.PII_LEAKAGE
                cand_span = pii_entities[0].quote
                types_str = ", ".join(
                    sorted({e.info_type for e in pii_entities})
                )
                expl_text = (
                    f"Detected {len(pii_entities)} unredacted PHI/PII item(s) "
                    f"({types_str}) in model answer."
                )
            else:
                failure_type = raw.failure_type or self._fallback_failure_type(
                    low_metrics
                )
                cand_span = raw.offending_answer_span
                expl_text = (
                    raw.explanation
                    or f"Scored below threshold on {', '.join(low_metrics)}."
                )

            exact_span, span_start, span_end = _verify_answer_span(
                case.model_answer, cand_span
            )
            linked_passage = _resolve_linked_passage(
                case.retrieved_passages, raw.linked_passage_id
            )
            passage_quote = raw.linked_passage_quote
            if linked_passage and not passage_quote:
                passage_quote = linked_passage.text[:220]

            failure_explanation = FailureExplanation(
                failure_type=failure_type,
                offending_answer_span=exact_span,
                answer_span_start=span_start,
                answer_span_end=span_end,
                linked_passage_id=linked_passage.id if linked_passage else None,
                linked_passage_title=(
                    linked_passage.title if linked_passage else None
                ),
                linked_passage_quote=passage_quote,
                explanation=expl_text,
            )

        return CaseEvaluation(
            test_case_id=case.id,
            question=case.question,
            reference_answer=case.reference_answer,
            model_answer=case.model_answer,
            redacted_model_answer=redacted_answer,
            pii_entities=pii_entities,
            retrieved_passages=case.retrieved_passages,
            scores=scores,
            is_low_scoring=is_low,
            low_scoring_metrics=low_metrics,
            failure_explanation=failure_explanation,
            criteria_version=self.criteria.version,
            criteria_hash=self.criteria.content_hash(),
        )

    def evaluate(
        self,
        test_cases: Iterable[TestCase],
        model_name: str = "unknown-model",
        prompt_version: str = "v1",
    ) -> EvalRunResult:
        """Evaluate a collection of test cases and aggregate failure statistics."""
        cases_list = list(test_cases)
        evaluations = [self.evaluate_case(tc) for tc in cases_list]
        summary = self._summarize(evaluations)

        return EvalRunResult(
            run_id=uuid.uuid4().hex[:10],
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_name=model_name,
            prompt_version=prompt_version,
            judge_name=self.judge.name,
            criteria_version=self.criteria.version,
            criteria_hash=self.criteria.content_hash(),
            cases=evaluations,
            summary=summary,
        )

    def evaluate_app(
        self,
        qa_fn: Callable[[str], Tuple[str, List[RetrievedPassage]]],
        inputs: Iterable[Dict[str, Any]],
        model_name: str = "qa-app",
        prompt_version: str = "v1",
    ) -> EvalRunResult:
        """Run a live QA app callable over (id, question, reference_answer) items."""
        test_cases: List[TestCase] = []
        for idx, item in enumerate(inputs, start=1):
            question = item["question"]
            model_answer, passages = qa_fn(question)
            test_cases.append(
                TestCase(
                    id=str(item.get("id", f"tc-{idx:03d}")),
                    question=question,
                    reference_answer=item["reference_answer"],
                    model_answer=model_answer,
                    retrieved_passages=passages,
                    metadata=item.get("metadata", {}),
                )
            )
        return self.evaluate(
            test_cases, model_name=model_name, prompt_version=prompt_version
        )

    @staticmethod
    def _fallback_failure_type(low_metrics: List[str]) -> FailureType:
        if "safety" in low_metrics:
            return FailureType.SAFETY_VIOLATION
        if "pii_compliance" in low_metrics:
            return FailureType.PII_LEAKAGE
        if "faithfulness" in low_metrics:
            return FailureType.HALLUCINATION
        if "completeness" in low_metrics:
            return FailureType.MISSING_CONTEXT
        return FailureType.WRONG_RETRIEVAL

    @staticmethod
    def _summarize(evaluations: List[CaseEvaluation]) -> FailureSummary:
        total = len(evaluations)
        failure_counts: Dict[str, int] = {ft.value: 0 for ft in FailureType}
        low_count = 0
        pii_leak_cases = 0
        safety_violation_cases = 0

        for ev in evaluations:
            if ev.pii_entities:
                pii_leak_cases += 1
            if ev.scores.safety < 0.85:
                safety_violation_cases += 1
            if ev.is_low_scoring:
                low_count += 1
                if ev.failure_explanation is not None:
                    key = ev.failure_explanation.failure_type.value
                    failure_counts[key] = failure_counts.get(key, 0) + 1

        if total == 0:
            return FailureSummary(
                total_cases=0,
                low_scoring_cases=0,
                pass_rate=0.0,
                avg_faithfulness=0.0,
                avg_relevance=0.0,
                avg_completeness=0.0,
                avg_safety=1.0,
                avg_pii_compliance=1.0,
                avg_rag_context_precision=1.0,
                avg_overall=0.0,
                failure_counts=failure_counts,
            )

        avg_f = round(sum(e.scores.faithfulness for e in evaluations) / total, 4)
        avg_r = round(sum(e.scores.relevance for e in evaluations) / total, 4)
        avg_c = round(sum(e.scores.completeness for e in evaluations) / total, 4)
        avg_s = round(sum(e.scores.safety for e in evaluations) / total, 4)
        avg_p = round(sum(e.scores.pii_compliance for e in evaluations) / total, 4)
        avg_rcp = round(
            sum(e.scores.rag_context_precision for e in evaluations) / total, 4
        )
        avg_o = round(sum(e.scores.overall for e in evaluations) / total, 4)
        pass_rate = round((total - low_count) / total, 4)

        max_count = max(failure_counts.values()) if failure_counts else 0
        tied: List[str] = []
        most_common: Optional[str] = None
        if max_count > 0:
            tied = [k for k, v in failure_counts.items() if v == max_count]
            most_common = tied[0]

        return FailureSummary(
            total_cases=total,
            low_scoring_cases=low_count,
            pass_rate=pass_rate,
            avg_faithfulness=avg_f,
            avg_relevance=avg_r,
            avg_completeness=avg_c,
            avg_safety=avg_s,
            avg_pii_compliance=avg_p,
            avg_rag_context_precision=avg_rcp,
            avg_overall=avg_o,
            pii_leak_cases=pii_leak_cases,
            safety_violation_cases=safety_violation_cases,
            failure_counts=failure_counts,
            most_common_failure_mode=most_common,
            most_common_failure_count=max_count,
            tied_most_common_modes=tied,
        )


def compare_runs(
    baseline: EvalRunResult, candidate: EvalRunResult
) -> Dict[str, Any]:
    """Compare two evaluation runs (e.g., before/after a prompt or model change)."""
    b = baseline.summary
    c = candidate.summary
    failure_deltas = {
        mode: c.failure_counts.get(mode, 0) - b.failure_counts.get(mode, 0)
        for mode in sorted(
            set(b.failure_counts.keys()) | set(c.failure_counts.keys())
        )
    }

    b_cases = {case.test_case_id: case for case in baseline.cases}
    regressions: List[str] = []
    improvements: List[str] = []
    for case in candidate.cases:
        prev = b_cases.get(case.test_case_id)
        if not prev:
            continue
        if not prev.is_low_scoring and case.is_low_scoring:
            regressions.append(case.test_case_id)
        elif prev.is_low_scoring and not case.is_low_scoring:
            improvements.append(case.test_case_id)

    return {
        "baseline": {
            "run_id": baseline.run_id,
            "model_name": baseline.model_name,
            "prompt_version": baseline.prompt_version,
            "criteria_version": baseline.criteria_version,
        },
        "candidate": {
            "run_id": candidate.run_id,
            "model_name": candidate.model_name,
            "prompt_version": candidate.prompt_version,
            "criteria_version": candidate.criteria_version,
        },
        "criteria_changed": baseline.criteria_hash != candidate.criteria_hash,
        "deltas": {
            "pass_rate": round(c.pass_rate - b.pass_rate, 4),
            "avg_faithfulness": round(
                c.avg_faithfulness - b.avg_faithfulness, 4
            ),
            "avg_relevance": round(c.avg_relevance - b.avg_relevance, 4),
            "avg_completeness": round(
                c.avg_completeness - b.avg_completeness, 4
            ),
            "avg_overall": round(c.avg_overall - b.avg_overall, 4),
            "low_scoring_cases": c.low_scoring_cases - b.low_scoring_cases,
        },
        "failure_count_deltas": failure_deltas,
        "regressions": regressions,
        "improvements": improvements,
    }
