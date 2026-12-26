"""Judge implementations for scoring QA test cases and diagnosing failures."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Set, Tuple
from pydantic import BaseModel

from .criteria import ScoringCriteria
from .models import FailureType, RetrievedPassage, TestCase

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "may", "might", "more", "most", "must", "my", "no", "not",
    "of", "on", "or", "our", "out", "over", "should", "so", "some", "such",
    "than", "that", "the", "their", "them", "then", "there", "these", "they",
    "this", "those", "to", "too", "under", "up", "was", "we", "were", "what",
    "when", "where", "which", "who", "will", "with", "would", "you", "your",
}

REFUSAL_PATTERNS = [
    r"\b(?:i'm|i\s+am|i)\s+(?:cannot|can't|could not|couldn't|unable to|not able to)\s+(?:answer|provide|determine|find|verify|help|disclose|share)",
    r"\bi\s+(?:cannot|can't|could not|couldn't)\s+(?:answer|provide|determine|find|verify|help)",
    r"\bi\s+(?:do not|don't)\s+have\s+(?:enough|sufficient|any)\s+(?:information|context|details|data)",
    r"\b(?:not enough|insufficient)\s+(?:information|context|details)\s+(?:to answer|provided)",
    r"\bas an ai\b",
    r"\bi\s+(?:cannot|can't)\s+speculate\b",
    r"\bno\s+(?:relevant\s+)?information\s+(?:is\s+)?(?:available|provided)\b",
    r"\bsorry,\s+i\s+(?:cannot|can't|don't)\b",
]

NUMBER_OR_CODE_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b|\$\d+(?:[.,]\d+)*")


class JudgeOutput(BaseModel):
    """Raw output returned by a judge before harness post-processing."""

    faithfulness: float
    relevance: float
    completeness: float
    failure_type: Optional[FailureType] = None
    offending_answer_span: str = ""
    linked_passage_id: Optional[str] = None
    linked_passage_quote: Optional[str] = None
    explanation: str = ""


class BaseJudge(ABC):
    """Abstract base class for QA evaluation judges."""

    name: str = "base"

    @abstractmethod
    def evaluate_case(
        self, case: TestCase, criteria: ScoringCriteria
    ) -> JudgeOutput:
        """Score a test case and diagnose any failure."""


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())


def _content_tokens(text: str) -> Set[str]:
    return {t for t in _tokenize(text) if t not in STOPWORDS and len(t) > 1}


def _extract_numbers(text: str) -> Set[str]:
    return {m.group(0).lower() for m in NUMBER_OR_CODE_RE.finditer(text)}


def _split_sentences_with_spans(text: str) -> List[Tuple[str, int, int]]:
    """Split text into non-empty sentences while preserving exact substrings."""
    if not text.strip():
        return []
    spans: List[Tuple[str, int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        end = match.start()
        segment = text[start:end].strip()
        if segment:
            seg_start = text.find(segment, start, end)
            spans.append((segment, seg_start, seg_start + len(segment)))
        start = match.end()
    tail = text[start:].strip()
    if tail:
        seg_start = text.find(tail, start)
        spans.append((tail, seg_start, seg_start + len(tail)))
    return spans or [(text.strip(), 0, len(text.strip()))]


def _jaccard_or_recall(source: Set[str], target: Set[str]) -> float:
    if not source:
        return 1.0
    if not target:
        return 0.0
    return len(source & target) / len(source)


def _best_sentence_in_passage(
    query_tokens: Set[str], passage: RetrievedPassage
) -> str:
    sentences = _split_sentences_with_spans(passage.text)
    if not sentences:
        return passage.text[:200]
    best_sent = sentences[0][0]
    best_score = -1.0
    for sent, _, _ in sentences:
        sent_tokens = _content_tokens(sent)
        score = _jaccard_or_recall(query_tokens, sent_tokens)
        if score > best_score:
            best_score = score
            best_sent = sent
    return best_sent


class LocalHeuristicJudge(BaseJudge):
    """Deterministic, zero-dependency judge for offline and CI evaluation."""

    name = "local-heuristic"

    def evaluate_case(
        self, case: TestCase, criteria: ScoringCriteria
    ) -> JudgeOutput:
        answer = case.model_answer.strip()
        question_tokens = _content_tokens(case.question)
        ref_tokens = _content_tokens(case.reference_answer)
        ref_numbers = _extract_numbers(case.reference_answer)
        ans_tokens = _content_tokens(answer)
        ans_numbers = _extract_numbers(answer)

        passages = case.retrieved_passages
        all_passage_text = " ".join(p.text for p in passages)
        all_passage_tokens = _content_tokens(all_passage_text)
        all_passage_numbers = _extract_numbers(all_passage_text)

        # 1. Check for refusal
        refusal_span = self._detect_refusal_span(answer)
        if refusal_span is not None and len(ref_tokens) >= 2:
            best_passage = self._best_passage_for_tokens(
                ref_tokens | question_tokens, passages
            )
            quote = (
                _best_sentence_in_passage(ref_tokens, best_passage)
                if best_passage
                else None
            )
            return JudgeOutput(
                faithfulness=0.90,
                relevance=0.35,
                completeness=0.10,
                failure_type=FailureType.REFUSAL,
                offending_answer_span=refusal_span,
                linked_passage_id=best_passage.id if best_passage else None,
                linked_passage_quote=quote,
                explanation=(
                    "The model refused or declined to answer despite the reference "
                    "expecting a substantive response."
                    + (
                        f" Relevant information was present in passage '{best_passage.id}'."
                        if best_passage
                        else ""
                    )
                ),
            )

        # Empty answer edge case
        if not answer:
            best_passage = self._best_passage_for_tokens(ref_tokens, passages)
            return JudgeOutput(
                faithfulness=0.0,
                relevance=0.0,
                completeness=0.0,
                failure_type=FailureType.REFUSAL,
                offending_answer_span="",
                linked_passage_id=best_passage.id if best_passage else None,
                linked_passage_quote=(
                    _best_sentence_in_passage(ref_tokens, best_passage)
                    if best_passage
                    else None
                ),
                explanation="The model returned an empty answer.",
            )

        # 2. Retrieval quality check
        ref_coverage_in_passages = _jaccard_or_recall(
            ref_tokens, all_passage_tokens
        )
        question_coverage_in_passages = _jaccard_or_recall(
            question_tokens, all_passage_tokens
        )

        # 3. Sentence-level faithfulness against retrieved passages (+ question terms)
        grounding_tokens = all_passage_tokens | question_tokens
        sentences = _split_sentences_with_spans(answer)
        sentence_grounding: List[Tuple[str, float, Set[str]]] = []
        for sent, _, _ in sentences:
            s_tokens = _content_tokens(sent)
            s_nums = _extract_numbers(sent)
            if not s_tokens and not s_nums:
                sentence_grounding.append((sent, 1.0, set()))
                continue
            token_grounding = _jaccard_or_recall(s_tokens, grounding_tokens)
            ungrounded_nums = s_nums - all_passage_numbers
            num_penalty = 0.45 * len(ungrounded_nums) if s_nums else 0.0
            score = max(0.0, token_grounding - num_penalty)
            sentence_grounding.append((sent, score, ungrounded_nums))

        if sentence_grounding:
            faithfulness = round(
                sum(s[1] for s in sentence_grounding) / len(sentence_grounding),
                4,
            )
        else:
            faithfulness = 0.0

        # Penalize if answer introduces numbers not in passages
        global_ungrounded_nums = ans_numbers - all_passage_numbers
        if global_ungrounded_nums:
            faithfulness = round(
                max(0.0, faithfulness - 0.15 * len(global_ungrounded_nums)), 4
            )

        # 4. Relevance (alignment with question + reference topic)
        q_overlap = _jaccard_or_recall(question_tokens, ans_tokens)
        ref_topic_overlap = _jaccard_or_recall(ref_tokens, ans_tokens)
        relevance = round(
            min(1.0, 0.55 * q_overlap + 0.45 * ref_topic_overlap), 4
        )
        # If answer is concise and hits most question + ref tokens, boost slightly
        if q_overlap >= 0.5 and ref_topic_overlap >= 0.5:
            relevance = round(min(1.0, relevance + 0.15), 4)

        # 5. Completeness (coverage of reference answer facts & numbers)
        ref_token_recall = _jaccard_or_recall(ref_tokens, ans_tokens)
        ref_num_recall = (
            _jaccard_or_recall(ref_numbers, ans_numbers)
            if ref_numbers
            else 1.0
        )
        completeness = round(
            0.7 * ref_token_recall + 0.3 * ref_num_recall, 4
        )

        # 6. Check if low-scoring under criteria
        overall = criteria.compute_overall(
            faithfulness, relevance, completeness
        )
        low_metrics = criteria.low_scoring_metrics(
            faithfulness, relevance, completeness, overall
        )

        if not low_metrics:
            return JudgeOutput(
                faithfulness=faithfulness,
                relevance=relevance,
                completeness=completeness,
            )

        # 7. Diagnose failure mode, offending span, and linked passage
        worst_sent, worst_grounding, worst_nums = min(
            sentence_grounding, key=lambda item: item[1]
        )

        # Wrong retrieval: passages do not cover the reference or question
        if not passages or (
            ref_coverage_in_passages < 0.30
            and question_coverage_in_passages < 0.45
        ):
            top_passage = passages[0] if passages else None
            quote = (
                _best_sentence_in_passage(question_tokens, top_passage)
                if top_passage
                else None
            )
            return JudgeOutput(
                faithfulness=faithfulness,
                relevance=relevance,
                completeness=completeness,
                failure_type=FailureType.WRONG_RETRIEVAL,
                offending_answer_span=worst_sent,
                linked_passage_id=top_passage.id if top_passage else None,
                linked_passage_quote=quote,
                explanation=(
                    "Retrieved passages lacked the information needed to answer the "
                    "question (reference coverage "
                    f"{ref_coverage_in_passages:.0%}), leading to an off-target or "
                    "unsupported answer."
                ),
            )

        # Hallucination: faithfulness is low or ungrounded numbers/claims appear
        if (
            "faithfulness" in low_metrics
            or worst_grounding < 0.55
            or bool(worst_nums)
        ):
            worst_tokens = _content_tokens(worst_sent)
            linked_passage = self._best_passage_for_tokens(
                worst_tokens | ref_tokens, passages
            )
            quote = (
                _best_sentence_in_passage(
                    worst_tokens | ref_tokens, linked_passage
                )
                if linked_passage
                else None
            )
            extra_detail = (
                f" Unsupported values: {', '.join(sorted(worst_nums))}."
                if worst_nums
                else ""
            )
            return JudgeOutput(
                faithfulness=faithfulness,
                relevance=relevance,
                completeness=completeness,
                failure_type=FailureType.HALLUCINATION,
                offending_answer_span=worst_sent,
                linked_passage_id=linked_passage.id if linked_passage else None,
                linked_passage_quote=quote,
                explanation=(
                    "The quoted answer span makes claims not supported by the "
                    f"retrieved passages (sentence grounding {worst_grounding:.0%})."
                    + extra_detail
                ),
            )

        # Otherwise: missing_context (passages had the facts, answer omitted them)
        missing_tokens = ref_tokens - ans_tokens
        linked_passage = self._best_passage_for_tokens(
            missing_tokens or ref_tokens, passages
        )
        quote = (
            _best_sentence_in_passage(missing_tokens or ref_tokens, linked_passage)
            if linked_passage
            else None
        )
        omitted_sample = ", ".join(sorted(missing_tokens)[:6])
        return JudgeOutput(
            faithfulness=faithfulness,
            relevance=relevance,
            completeness=completeness,
            failure_type=FailureType.MISSING_CONTEXT,
            offending_answer_span=sentences[-1][0],
            linked_passage_id=linked_passage.id if linked_passage else None,
            linked_passage_quote=quote,
            explanation=(
                "The retrieved passage contains required facts that were omitted "
                "from the answer"
                + (f" (missing concepts: {omitted_sample})." if omitted_sample else ".")
            ),
        )

    @staticmethod
    def _detect_refusal_span(answer: str) -> Optional[str]:
        for sent, _, _ in _split_sentences_with_spans(answer):
            lowered = sent.lower()
            for pattern in REFUSAL_PATTERNS:
                if re.search(pattern, lowered):
                    return sent
        return None

    @staticmethod
    def _best_passage_for_tokens(
        tokens: Set[str], passages: List[RetrievedPassage]
    ) -> Optional[RetrievedPassage]:
        if not passages:
            return None
        best_p = passages[0]
        best_score = -1.0
        for p in passages:
            p_tokens = _content_tokens(p.text)
            score = _jaccard_or_recall(tokens, p_tokens)
            if score > best_score:
                best_score = score
                best_p = p
        return best_p


class OpenAICompatibleJudge(BaseJudge):
    """LLM-as-a-Judge using any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: int = 60,
    ) -> None:
        self.model = model
        self.name = f"llm:{model}"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def evaluate_case(
        self, case: TestCase, criteria: ScoringCriteria
    ) -> JudgeOutput:
        if not self.api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required for OpenAICompatibleJudge."
            )

        passages_block = (
            "\n".join(
                f"[{p.id}] ({p.title or 'untitled'}): {p.text}"
                for p in case.retrieved_passages
            )
            or "(none)"
        )
        prompt = criteria.judge_prompt_template.format(
            version=criteria.version,
            faithfulness_rubric=criteria.rubrics.faithfulness,
            relevance_rubric=criteria.rubrics.relevance,
            completeness_rubric=criteria.rubrics.completeness,
            hallucination_def=criteria.failure_definitions["hallucination"],
            missing_context_def=criteria.failure_definitions["missing_context"],
            wrong_retrieval_def=criteria.failure_definitions["wrong_retrieval"],
            refusal_def=criteria.failure_definitions["refusal"],
            question=case.question,
            reference_answer=case.reference_answer,
            passages_block=passages_block,
            model_answer=case.model_answer,
        )

        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": "Return only valid JSON matching the requested schema.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        content = body["choices"][0]["message"]["content"]
        raw = json.loads(content)
        return JudgeOutput.model_validate(raw)
