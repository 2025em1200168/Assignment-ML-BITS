"""Evaluate a trained artifact on the deterministic held-out test partition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier

from churn_ml.data_pipeline import load_dataset, split_dataset
from churn_ml.metrics import classification_metrics


def evaluate(
    data_path: str | Path,
    artifact_path: str | Path,
) -> dict[str, object]:
    X, y = load_dataset(data_path)
    splits = split_dataset(X, y)
    artifact = joblib.load(artifact_path)
    if list(splits.feature_columns) != artifact["feature_columns"]:
        raise ValueError("Dataset feature columns/order do not match the model artifact.")

    model = artifact["model"]
    threshold = float(artifact["threshold"])
    probabilities = model.predict_proba(splits.X_test)[:, 1]

    baseline = DummyClassifier(strategy="prior")
    baseline.fit(splits.X_train, splits.y_train)
    baseline_probabilities = baseline.predict_proba(splits.X_test)[:, 1]
    return {
        "test_rows": len(splits.y_test),
        "threshold": threshold,
        "prior_dummy": classification_metrics(
            splits.y_test.to_numpy(), baseline_probabilities, 0.5
        ),
        "class_weighted_random_forest": classification_metrics(
            splits.y_test.to_numpy(), probabilities, threshold
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Telco-Customer-Churn.csv")
    parser.add_argument("--artifact", default="artifacts/churn_model.joblib")
    parser.add_argument("--output", help="Optional JSON output path.")
    arguments = parser.parse_args()
    results = evaluate(arguments.data, arguments.artifact)
    rendered = json.dumps(results, indent=2)
    if arguments.output:
        output_path = Path(arguments.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
