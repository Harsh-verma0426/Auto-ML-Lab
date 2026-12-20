import pandas as pd

from automl.data_inspector import infer_column_type
from automl.problem_detection.schemas import TargetProfile

def analyze_target(series: pd.Series) -> TargetProfile:

    name = series.name

    dtype = str(series.dtype)

    inferred_data_type = infer_column_type(series)

    total_count = len(series)

    non_missing_count = series.count()

    missing_count = total_count - non_missing_count

    unique_count = series.nunique()

    missing_ratio = (
        missing_count / total_count
        if total_count > 0
        else 0.0
    )

    unique_ratio = (
        unique_count / non_missing_count
        if non_missing_count > 0
        else 0.0
    )

    is_numeric = (
        pd.api.types.is_numeric_dtype(series) 
        and not pd.api.types.is_bool_dtype(series)
        )

    non_null = series.dropna()

    if not is_numeric or non_null.empty:
        is_integer_like = False

    elif pd.api.types.is_integer_dtype(series):
        is_integer_like = True

    else:
        is_integer_like = bool((non_null % 1 == 0).all())


    is_constant = series.nunique() == 1


    return TargetProfile(
        name=name,
        dtype=dtype,
        inferred_data_type=inferred_data_type,
        total_count=total_count,
        non_missing_count=non_missing_count,
        missing_count=missing_count,
        unique_count=unique_count,
        missing_ratio=missing_ratio,
        unique_ratio=unique_ratio,
        is_numeric=is_numeric,
        is_integer_like=is_integer_like,
        is_constant=is_constant,
    )

