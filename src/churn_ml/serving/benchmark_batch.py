"""Measure end-to-end batch scoring throughput."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import joblib
import pandas as pd

from churn_ml.serving.predict_batch import predict_batch


def benchmark_batch(
    input_path: str | Path,
    artifact_path: str | Path,
) -> dict[str, float | int]:
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        input_path = Path(input_path)
        source = pd.read_csv(input_path)
        artifact = joblib.load(artifact_path)
        target_column = artifact["target_column"]
        if target_column in source.columns:
            source = source.drop(columns=[target_column])
        scoring_input = temporary_path / "scoring_input.csv"
        source.to_csv(scoring_input, index=False)
        output_path = temporary_path / "predictions.csv"
        started = time.perf_counter()
        records = predict_batch(scoring_input, output_path, artifact_path)
        elapsed_seconds = time.perf_counter() - started

    return {
        "records": records,
        "wall_time_seconds": elapsed_seconds,
        "records_per_second": records / elapsed_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--artifact", default="artifacts/churn_model.joblib")
    parser.add_argument("--output", default="reports/batch_benchmark.json")
    arguments = parser.parse_args()
    report = benchmark_batch(arguments.input, arguments.artifact)
    output_path = Path(arguments.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2)
    output_path.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
