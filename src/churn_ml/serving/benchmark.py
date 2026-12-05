"""Measure per-request latency for the running prediction API."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import joblib
import pandas as pd

from churn_ml.data_pipeline import normalize_numeric_features


def benchmark(
    input_path: str | Path,
    requests_count: int,
    url: str,
    artifact_path: str | Path,
) -> dict[str, float | int]:
    if requests_count < 100:
        raise ValueError("Use at least 100 requests for the assignment benchmark.")
    artifact = joblib.load(artifact_path)
    data = pd.read_csv(input_path)
    features = artifact["feature_columns"]
    missing = sorted(set(features) - set(data.columns))
    if missing:
        raise ValueError(f"Benchmark input is missing feature columns: {missing}.")
    if data.empty:
        raise ValueError("Benchmark input must contain at least one row.")

    frame = data.loc[:, features]
    frame = normalize_numeric_features(frame, artifact["numeric_columns"])
    frame = frame.astype(object).where(pd.notna(frame), None)
    rows = frame.to_dict(orient="records")
    warmup_requests = 5

    def send_request(record: dict[str, object]) -> None:
        body = json.dumps({"records": [record]}).encode("utf-8")
        request = Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=30) as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Prediction request returned HTTP {response.status}."
                    )
                response.read()
        except (HTTPError, URLError) as error:
            raise RuntimeError(f"Prediction request failed: {error}") from error

    for index in range(warmup_requests):
        send_request(rows[index % len(rows)])

    latencies_ms: list[float] = []
    for index in range(requests_count):
        record = rows[index % len(rows)]
        started = time.perf_counter()
        try:
            send_request(record)
        except RuntimeError as error:
            raise RuntimeError(
                f"Benchmark request {index + 1} failed: {error}"
            ) from error
        latencies_ms.append((time.perf_counter() - started) * 1000)

    values = pd.Series(latencies_ms)
    return {
        "requests": requests_count,
        "warmup_requests": warmup_requests,
        "p50_latency_ms": float(values.quantile(0.50)),
        "p95_latency_ms": float(values.quantile(0.95)),
        "p99_latency_ms": float(values.quantile(0.99)),
        "throughput_requests_per_second": float(
            requests_count / (sum(latencies_ms) / 1000)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--artifact", default="artifacts/churn_model.joblib")
    parser.add_argument("--output")
    arguments = parser.parse_args()
    report = benchmark(
        arguments.input,
        arguments.requests,
        arguments.url,
        arguments.artifact,
    )
    rendered = json.dumps(report, indent=2)
    if arguments.output:
        output = Path(arguments.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
