import pandas as pd

from automl.problem_detection.schemas import (
    ProblemType,
    ProblemSubtype,
    TargetProfile,
    RuleEvidence,
    DetectionResult,
)



from automl.problem_detection.target_analyzer import analyze_target
from automl.problem_detection.rules import evaluate_rules

MIN_SCORE= 25
MIN_MARGIN = 20

def aggregate_scores(
        evidence: list[RuleEvidence]
) -> dict[ProblemType, float]:

    scores = {
        ProblemType.CLASSIFICATION: 0.0,
        ProblemType.REGRESSION: 0.0,
    }

    for item in evidence:
        scores[item.task] += item.score

    return scores

def determine_subtype(
        task: ProblemType,
        profile: TargetProfile,
) -> ProblemSubtype:

    if task == ProblemType.CLASSIFICATION:

        if profile.unique_count == 2:

            return ProblemSubtype.BINARY

        return ProblemSubtype.MULTICLASS

    if task == ProblemType.REGRESSION:

        if not profile.is_integer_like:

            return ProblemSubtype.CONTINUOUS

    return ProblemSubtype.UNKNOWN

def detect_problem(
        series: pd.Series
) -> DetectionResult:

    profile = analyze_target(series)

    if profile.non_missing_count == 0:

        return DetectionResult(
            task=ProblemType.UNKNOWN,
            subtype=ProblemSubtype.UNKNOWN,
            target=profile.name,
            decision_score=0,
            warnings=["No observed target values"],
            requires_confirmation=True,
        )

    if profile.is_constant:

        return DetectionResult(
            task=ProblemType.UNKNOWN,
            subtype=ProblemSubtype.UNKNOWN,
            target=profile.name,
            decision_score=0,
            warnings=["Target contains only one distinct value"],
            requires_confirmation=True,
        )

    evidence = evaluate_rules(profile)

    scores = aggregate_scores(evidence)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_task, best_score = ranked[0]
    _, second_score = ranked[1]

    margin = best_score - second_score

    reasons = [
        item.reason
        for item in evidence
        if item.task == best_task
    ]

    warnings = []

    requires_confirmation = False

    if best_score < MIN_SCORE:

        best_task = ProblemType.UNKNOWN
        requires_confirmation = True

        warnings.append(
            "Insufficient evidence to determine problem type"
        )

    elif margin < MIN_MARGIN:

        requires_confirmation = True

        warnings.append(
            "Classification and regression scores are close"
        )

        if margin==0:
            best_task = ProblemType.UNKNOWN

    if (
        profile.is_integer_like
        and profile.unique_count>2
        and best_task == ProblemType.CLASSIFICATION
    ):

        requires_confirmation = True

        warnings.append(
            "Integer target may represent classes or counts"
        )

    if (
        profile.is_integer_like
        and profile.unique_ratio >= 0.95
    ):

        requires_confirmation = True

        warnings.append(
            "High-cardinality integer target may be an identifier"
        )

    if profile.missing_count > 0:

        warnings.append(
            f"Target contains {profile.missing_count} missing values"
        )

    subtype = determine_subtype(
        best_task,
        profile,
    )

    return DetectionResult(
        task=best_task,
        subtype=subtype,
        target=profile.name,
        decision_score=best_score,
        reasons=reasons,
        warnings=warnings,
        requires_confirmation=requires_confirmation,
    )