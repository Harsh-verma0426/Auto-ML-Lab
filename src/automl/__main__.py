import argparse
import json

from pathlib import Path

import pandas as pd

from automl.data_inspector import inspect_dataframe
from automl.benchmark import benchmark


def main():

    parser = argparse.ArgumentParser(
        description="AutoML Lab - Automated Machine Learning"
    )

    parser.add_argument(
        "dataset",
        help="Path to a CSV dataset",
    )

    parser.add_argument(
        "--target",
        help="Target column name",
    )

    parser.add_argument(
        "--task",
        choices=["classification", "regression"],
        help="Machine learning task",
    )

    parser.add_argument(
        "--drop",
        nargs="*",
        default=[],
        help="Columns to exclude from training",
    )

    args = parser.parse_args()

    dataset_path = Path(args.dataset)

    if not dataset_path.is_file():
        parser.error(
            f"Dataset not found: {dataset_path}"
        )

    if (args.target is None) != (args.task is None):
        parser.error(
            "Provide both --target and --task for training."
        )

    try:
        df = pd.read_csv(dataset_path)

        # Dataset inspection
        report = inspect_dataframe(df)

        # Automated model comparison
        if args.target is not None:

            report["benchmark"] = benchmark(
                df=df,
                target=args.target,
                task=args.task,
                drop=args.drop,
            )

        print(json.dumps(report, indent=4))

    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()