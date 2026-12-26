"""LLM Question-Answering Evaluation Harness."""

from .criteria import CriteriaRegistry, ScoringCriteria, load_criteria
from .evaluator import EvalHarness, compare_runs
from .judges import BaseJudge, LocalHeuristicJudge, OpenAICompatibleJudge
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
from .reporters import (
    render_html_dashboard,
    render_markdown_report,
    render_terminal_dashboard,
)

__all__ = [
    "BaseJudge",
    "CaseEvaluation",
    "CriteriaRegistry",
    "EvalHarness",
    "EvalRunResult",
    "FailureExplanation",
    "FailureSummary",
    "FailureType",
    "LocalHeuristicJudge",
    "MetricScores",
    "OpenAICompatibleJudge",
    "RetrievedPassage",
    "ScoringCriteria",
    "TestCase",
    "compare_runs",
    "load_criteria",
    "render_html_dashboard",
    "render_markdown_report",
    "render_terminal_dashboard",
]
