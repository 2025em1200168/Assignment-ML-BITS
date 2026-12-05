"""Train, tune, evaluate, and serialize the churn model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from churn_ml.data_pipeline import (
    ID_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset,
    split_dataset,
)
from churn_ml.metrics import classification_metrics, select_f1_threshold


def run_training(
    data_path: str | Path,
    artifact_path: str | Path,
    metrics_path: str | Path,
) -> dict[str, object]:
    X, y = load_dataset(data_path)
    splits = split_dataset(X, y)

    model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(splits.X_train)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(splits.X_train, splits.y_train)

    validation_probabilities = model.predict_proba(splits.X_validation)[:, 1]
    threshold = select_f1_threshold(
        splits.y_validation.to_numpy(), validation_probabilities
    )
    test_probabilities = model.predict_proba(splits.X_test)[:, 1]

    baseline = DummyClassifier(strategy="prior")
    baseline.fit(splits.X_train, splits.y_train)
    baseline_probabilities = baseline.predict_proba(splits.X_test)[:, 1]

    report: dict[str, object] = {
        "split": {
            "strategy": "stratified 70/15/15",
            "random_state": RANDOM_STATE,
            "train_rows": len(splits.y_train),
            "validation_rows": len(splits.y_validation),
            "test_rows": len(splits.y_test),
        },
        "threshold_selection": {
            "method": "positive-class F1 maximization on validation split",
            "threshold": threshold,
        },
        "positive_rate": {
            "train": float(splits.y_train.mean()),
            "validation": float(splits.y_validation.mean()),
            "test": float(splits.y_test.mean()),
        },
        "test_metrics": {
            "prior_dummy": classification_metrics(
                splits.y_test.to_numpy(), baseline_probabilities, 0.5
            ),
            "class_weighted_random_forest": classification_metrics(
                splits.y_test.to_numpy(), test_probabilities, threshold
            ),
        },
    }

    numeric_columns = list(
        splits.X_train.select_dtypes(include=["number"]).columns
    )
    artifact = {
        "model": model,
        "threshold": threshold,
        "feature_columns": list(splits.feature_columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": [
            column for column in splits.X_train.columns if column not in numeric_columns
        ],
        "target_column": TARGET_COLUMN,
        "id_column": ID_COLUMN,
        "random_state": RANDOM_STATE,
    }
    artifact_file = Path(artifact_path)
    metrics_file = Path(metrics_path)
    artifact_file.parent.mkdir(parents=True, exist_ok=True)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_file)
    metrics_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Telco-Customer-Churn.csv")
    parser.add_argument("--artifact", default="artifacts/churn_model.joblib")
    parser.add_argument("--metrics", default="reports/test_metrics.json")
    arguments = parser.parse_args()
    report = run_training(arguments.data, arguments.artifact, arguments.metrics)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
