from dataclasses import dataclass, field
from enum import StrEnum


class ProblemType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    UNKNOWN = "unknown"


class ProblemSubtype(StrEnum):
    BINARY = "binary"
    MULTICLASS = "multiclass"
    CONTINUOUS = "continuous"
    UNKNOWN = "unknown"


@dataclass
class TargetProfile:
    name: str
    dtype: str
    inferred_data_type: str

    total_count: int
    non_missing_count: int
    missing_count: int
    unique_count: int

    missing_ratio: float
    unique_ratio: float

    is_numeric: bool
    is_integer_like: bool
    is_constant: bool


@dataclass
class DetectionResult:
    task: ProblemType
    subtype: ProblemSubtype
    target: str
    decision_score: float

    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    requires_confirmation: bool = False

@dataclass(frozen=True)
class RuleEvidence:
    task: ProblemType
    score: float
    reason: str