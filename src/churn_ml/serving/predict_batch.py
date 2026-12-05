"""Score a CSV file and write predictions while preserving record order."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from churn_ml.data_pipeline import normalize_numeric_features


def predict_batch(
    input_path: str | Path,
    output_path: str | Path,
    artifact_path: str | Path,
) -> int:
    source = pd.read_csv(input_path)
    artifact = joblib.load(artifact_path)
    features = artifact["feature_columns"]
    missing = sorted(set(features) - set(source.columns))
    unexpected = sorted(set(source.columns) - set(features) - {artifact["id_column"]})
    if missing or unexpected:
        raise ValueError(
            f"Invalid input columns; missing={missing}, unexpected={unexpected}."
        )

    frame = source.loc[:, features]
    frame = normalize_numeric_features(frame, artifact["numeric_columns"])
    probabilities = artifact["model"].predict_proba(frame)[:, 1]
    output = pd.DataFrame()
    id_column = artifact["id_column"]
    if id_column and id_column in source.columns:
        output[id_column] = source[id_column]
    output["churn_probability"] = probabilities
    output["predicted_churn"] = (
        probabilities >= float(artifact["threshold"])
    ).astype("int8")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(destination, index=False)
    return len(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--artifact", default="artifacts/churn_model.joblib")
    arguments = parser.parse_args()
    rows = predict_batch(arguments.input, arguments.output, arguments.artifact)
    print(f"Scored {rows} records -> {arguments.output}")


if __name__ == "__main__":
    main()
