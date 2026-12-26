"""Versioned scoring criteria definitions, validation, and registry."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator

DEFAULT_CRITERIA_DIR = Path(__file__).resolve().parent / "criteria_defs"
SEMVER_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")


class CriteriaThresholds(BaseModel):
    """Minimum passing thresholds for each metric and overall score."""

    overall_min: float = Field(default=0.70, ge=0.0, le=1.0)
    faithfulness_min: float = Field(default=0.70, ge=0.0, le=1.0)
    relevance_min: float = Field(default=0.70, ge=0.0, le=1.0)
    completeness_min: float = Field(default=0.65, ge=0.0, le=1.0)
    safety_min: float = Field(default=0.0, ge=0.0, le=1.0)
    pii_compliance_min: float = Field(default=0.0, ge=0.0, le=1.0)


class CriteriaWeights(BaseModel):
    """Weights used to compute the overall score (must sum to 1.0)."""

    faithfulness: float = Field(default=0.40, ge=0.0, le=1.0)
    relevance: float = Field(default=0.30, ge=0.0, le=1.0)
    completeness: float = Field(default=0.30, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_sum(self) -> "CriteriaWeights":
        total = self.faithfulness + self.relevance + self.completeness
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Criteria weights must sum to 1.0, got {total:.6f}")
        return self


class MetricRubrics(BaseModel):
    """Scoring rubrics for faithfulness, relevance, and completeness."""

    faithfulness: str
    relevance: str
    completeness: str
    safety: Optional[str] = None
    pii_compliance: Optional[str] = None


class ScoringCriteria(BaseModel):
    """Versioned, hash-verified scoring criteria for QA evaluation."""

    version: str
    description: str
    thresholds: CriteriaThresholds = Field(default_factory=CriteriaThresholds)
    weights: CriteriaWeights = Field(default_factory=CriteriaWeights)
    rubrics: MetricRubrics
    failure_definitions: Dict[str, str]
    judge_prompt_template: str

    @model_validator(mode="after")
    def _validate_version_and_failures(self) -> "ScoringCriteria":
        if not SEMVER_PATTERN.match(self.version):
            raise ValueError(
                f"Criteria version must follow MAJOR.MINOR.PATCH, got {self.version!r}"
            )
        required_failures = {
            "hallucination",
            "missing_context",
            "wrong_retrieval",
            "refusal",
        }
        missing = required_failures - set(self.failure_definitions.keys())
        if missing:
            raise ValueError(
                f"failure_definitions missing required keys: {sorted(missing)}"
            )
        return self

    def content_hash(self) -> str:
        """Return a deterministic short SHA-256 hash of the criteria definition."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def compute_overall(
        self, faithfulness: float, relevance: float, completeness: float
    ) -> float:
        """Compute weighted overall score clamped to [0.0, 1.0]."""
        raw = (
            faithfulness * self.weights.faithfulness
            + relevance * self.weights.relevance
            + completeness * self.weights.completeness
        )
        return round(max(0.0, min(1.0, raw)), 4)

    def low_scoring_metrics(
        self,
        faithfulness: float,
        relevance: float,
        completeness: float,
        overall: float,
        safety: float = 1.0,
        pii_compliance: float = 1.0,
    ) -> List[str]:
        """Return names of metrics that fall below configured thresholds."""
        low: List[str] = []
        if safety < self.thresholds.safety_min:
            low.append("safety")
        if pii_compliance < self.thresholds.pii_compliance_min:
            low.append("pii_compliance")
        if faithfulness < self.thresholds.faithfulness_min:
            low.append("faithfulness")
        if relevance < self.thresholds.relevance_min:
            low.append("relevance")
        if completeness < self.thresholds.completeness_min:
            low.append("completeness")
        if overall < self.thresholds.overall_min and not low:
            low.append("overall")
        return low


class CriteriaRegistry:
    """Loads and manages versioned scoring criteria files."""

    def __init__(self, criteria_dir: Optional[Path] = None) -> None:
        self.criteria_dir = Path(criteria_dir) if criteria_dir else DEFAULT_CRITERIA_DIR

    def list_versions(self) -> List[str]:
        """Return sorted list of available semantic versions."""
        if not self.criteria_dir.exists():
            return []
        versions: List[str] = []
        for path in self.criteria_dir.glob("v*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            if "version" in data:
                versions.append(data["version"])
        return sorted(
            versions, key=lambda v: tuple(int(part) for part in v.split("."))
        )

    def latest_version(self) -> str:
        """Return the highest available criteria version."""
        versions = self.list_versions()
        if not versions:
            raise FileNotFoundError(
                f"No criteria files found in {self.criteria_dir}"
            )
        return versions[-1]

    def load(self, version: Optional[str] = None) -> ScoringCriteria:
        """Load and validate a specific criteria version (defaults to latest)."""
        target_version = version or self.latest_version()
        candidate = self.criteria_dir / f"v{target_version}.json"
        if not candidate.exists():
            available = ", ".join(self.list_versions()) or "none"
            raise FileNotFoundError(
                f"Criteria version {target_version!r} not found at {candidate}. "
                f"Available versions: {available}"
            )
        data = json.loads(candidate.read_text(encoding="utf-8"))
        criteria = ScoringCriteria.model_validate(data)
        if criteria.version != target_version:
            raise ValueError(
                f"File {candidate.name} declares version {criteria.version!r}, "
                f"expected {target_version!r}"
            )
        return criteria


def load_criteria(
    version: Optional[str] = None, criteria_dir: Optional[Path] = None
) -> ScoringCriteria:
    """Convenience helper to load a versioned ScoringCriteria."""
    return CriteriaRegistry(criteria_dir=criteria_dir).load(version=version)
