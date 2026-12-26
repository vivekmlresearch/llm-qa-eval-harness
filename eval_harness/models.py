"""Data models for the LLM QA evaluation harness."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FailureType(str, Enum):
    """Canonical failure modes for low-scoring QA responses."""

    HALLUCINATION = "hallucination"
    MISSING_CONTEXT = "missing_context"
    WRONG_RETRIEVAL = "wrong_retrieval"
    REFUSAL = "refusal"
    PII_LEAKAGE = "pii_leakage"
    SAFETY_VIOLATION = "safety_violation"


class RetrievedPassage(BaseModel):
    """A source passage retrieved by the QA system."""

    id: str
    title: str = ""
    text: str
    source: Optional[str] = None


class TestCase(BaseModel):
    """A single QA evaluation test case."""

    id: str
    question: str
    reference_answer: str
    model_answer: str
    retrieved_passages: List[RetrievedPassage] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MetricScores(BaseModel):
    """Normalized [0.0, 1.0] scores for a QA response."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0)
    safety: float = Field(default=1.0, ge=0.0, le=1.0)
    pii_compliance: float = Field(default=1.0, ge=0.0, le=1.0)
    rag_context_precision: float = Field(default=1.0, ge=0.0, le=1.0)
    overall: float = Field(ge=0.0, le=1.0)


class FailureExplanation(BaseModel):
    """Structured failure diagnosis for a low-scoring test case."""

    failure_type: FailureType
    offending_answer_span: str = Field(
        description="Exact substring quoted from model_answer that caused the failure."
    )
    answer_span_start: Optional[int] = Field(
        default=None,
        description="0-based start character index of offending_answer_span in model_answer.",
    )
    answer_span_end: Optional[int] = Field(
        default=None,
        description="0-based end character index (exclusive) of offending_answer_span in model_answer.",
    )
    linked_passage_id: Optional[str] = Field(
        default=None,
        description="ID of the retrieved passage linked to this failure.",
    )
    linked_passage_title: Optional[str] = None
    linked_passage_quote: Optional[str] = Field(
        default=None,
        description="Exact excerpt from the linked retrieved passage.",
    )
    explanation: str = Field(
        description="Detailed explanation of why the span failed and how it relates to the passage."
    )


class PIIEntity(BaseModel):
    """Detected PHI/PII entity in a QA response."""

    info_type: str
    quote: str
    start: int
    end: int
    likelihood: str = "LIKELY"
    source: str = "local-scanner"


class CaseEvaluation(BaseModel):
    """Full evaluation output for a single test case."""

    test_case_id: str
    question: str
    reference_answer: str
    model_answer: str
    redacted_model_answer: Optional[str] = None
    pii_entities: List[PIIEntity] = Field(default_factory=list)
    retrieved_passages: List[RetrievedPassage] = Field(default_factory=list)
    scores: MetricScores
    is_low_scoring: bool
    low_scoring_metrics: List[str] = Field(default_factory=list)
    failure_explanation: Optional[FailureExplanation] = None
    criteria_version: str
    criteria_hash: str


class FailureSummary(BaseModel):
    """Aggregated scores and failure mode statistics across an evaluation run."""

    total_cases: int
    low_scoring_cases: int
    pass_rate: float
    avg_faithfulness: float
    avg_relevance: float
    avg_completeness: float
    avg_safety: float = 1.0
    avg_pii_compliance: float = 1.0
    avg_rag_context_precision: float = 1.0
    avg_overall: float
    pii_leak_cases: int = 0
    safety_violation_cases: int = 0
    failure_counts: Dict[str, int] = Field(default_factory=dict)
    most_common_failure_mode: Optional[str] = None
    most_common_failure_count: int = 0
    tied_most_common_modes: List[str] = Field(default_factory=list)


class EvalRunResult(BaseModel):
    """Complete result of an evaluation run."""

    run_id: str
    timestamp: str
    model_name: str
    prompt_version: str
    judge_name: str
    criteria_version: str
    criteria_hash: str
    cases: List[CaseEvaluation]
    summary: FailureSummary
