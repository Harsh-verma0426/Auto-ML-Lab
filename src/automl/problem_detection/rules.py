from automl.problem_detection.schemas import (
    TargetProfile,
    ProblemType,
    RuleEvidence,
)

def cardinality_rule(profile: TargetProfile) -> RuleEvidence | None:

    if profile.unique_count == 2:

        return RuleEvidence(
            task=ProblemType.CLASSIFICATION,
            score=40,
            reason="Target contain two distinct values",
        )

    if (
        3 <= profile.unique_count <= 20
        and profile.unique_ratio <= 0.10
    ):

        return RuleEvidence(
            task=ProblemType.CLASSIFICATION,
            score=25,
            reason="Target has low cardinality",
        )

    if (
        profile.is_numeric
        and profile.unique_count > 20
        and profile.unique_ratio >= 0.50
    ):

        return RuleEvidence(
            task=ProblemType.REGRESSION,
            score=30,
            reason="Numeric target has high cardinality",
        )

    return None

def dtype_rule(profile: TargetProfile) -> RuleEvidence | None:

    if profile.inferred_data_type == 'boolean':

        return RuleEvidence(
            task=ProblemType.CLASSIFICATION,
            score=50, 
            reason="Target has a boolean data type",
        )

    if (
        profile.inferred_data_type in (
            "categorical",
            "text_or_mixed",
        )
        and 2 <= profile.unique_count <= 20
        and profile.unique_ratio <= 0.10
    ):

        return RuleEvidence(
            task=ProblemType.CLASSIFICATION,
            score=30,
            reason="Target contains repeated categorical labels",
        )

    return None

def numeric_rule(profile: TargetProfile) -> RuleEvidence | None:

    if not profile.is_numeric:
        return None

    if profile.non_missing_count == 0:
        return None

    if profile.is_integer_like:

        return RuleEvidence(
            task=ProblemType.CLASSIFICATION,
            score=5, 
            reason="Target contains integer-like values",
        )

    return RuleEvidence(
        task=ProblemType.REGRESSION,
        score=25,
        reason="Target contains fractional numerical values",
    )

def evaluate_rules(
        profile: TargetProfile
) -> list[RuleEvidence]:

    if profile.non_missing_count == 0:
        return []

    if profile.is_constant:
        return []

    rules = [
        cardinality_rule,
        dtype_rule,
        numeric_rule,
    ]

    evidence = []

    for rule in rules:

        result = rule(profile)

        if result is not None:
            evidence.append(result)

    return evidence