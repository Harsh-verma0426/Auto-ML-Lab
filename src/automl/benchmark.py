import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
)

from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
)

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


def benchmark(
    df: pd.DataFrame,
    target: str,
    task: str,
    drop: tuple = (),
) -> dict:

    # Validate inputs
    if target not in df or target in drop:
        raise ValueError(
            "Choose a valid target and keep it out of --drop."
        )

    if task not in ("classification", "regression"):
        raise ValueError("Unsupported machine learning task.")

    # Remove unwanted columns and unusable rows
    data = df.drop(
        columns=list(drop),
        errors="raise",
    )

    data = data.dropna(subset=[target])
    data = data.drop_duplicates()

    # Separate independent and dependent variables
    X = data.drop(columns=target)
    y = data[target]

    if X.empty or len(y) < 3 or y.nunique() < 2:
        raise ValueError(
            "Need features, 3+ rows and a varying target."
        )

    # Identify feature types
    numeric = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = [
        column
        for column in X.columns
        if column not in numeric
    ]

    # Numerical preprocessing
    numeric_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )

    # Categorical preprocessing
    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )

    # Combine preprocessing pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical),
    ])

    # Classification configuration
    if task == "classification":

        if y.value_counts().min() < 3:
            raise ValueError(
                "Each class needs at least 3 examples."
            )

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        )

        scoring = "f1_macro"

        models = [
            DummyClassifier(
                strategy="most_frequent"
            ),

            LogisticRegression(
                max_iter=1000
            ),

            RandomForestClassifier(
                random_state=42
            ),
        ]

    # Regression configuration
    else:

        y = pd.to_numeric(y, errors="raise")

        cv = KFold(
            n_splits=3,
            shuffle=True,
            random_state=42,
        )

        scoring = "neg_mean_absolute_error"

        models = [
            DummyRegressor(
                strategy="median"
            ),

            Ridge(
                solver="lsqr"
            ),

            RandomForestRegressor(
                random_state=42
            ),
        ]

    # Model training and evaluation
    results = []

    for model in models:

        pipeline = make_pipeline(
            preprocessor,
            model,
        )

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            error_score="raise",
        )

        if task == "regression":
            scores = -scores

        results.append({
            "model": type(model).__name__,
            "mean": float(scores.mean()),
            "std": float(scores.std()),
        })

    # Rank models
    leaderboard = sorted(
        results,
        key=lambda result: result["mean"],
        reverse=task == "classification",
    )

    return {
        "task": task,
        "target": target,
        "rows_used": len(data),
        "rows_removed": len(df) - len(data),
        "numerical_features": numeric,
        "categorical_features": categorical,
        "metric": (
            "MAE"
            if task == "regression"
            else "macro F1"
        ),
        "best_model": leaderboard[0]["model"],
        "leaderboard": leaderboard,
    }