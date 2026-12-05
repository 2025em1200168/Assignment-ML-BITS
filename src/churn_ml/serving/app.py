"""FastAPI service for online churn predictions."""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from churn_ml.serving.schemas import PredictRequest, PredictResponse, Prediction


DEFAULT_ARTIFACT_PATH = Path("artifacts/churn_model.joblib")


def create_app(artifact_path: str | Path = DEFAULT_ARTIFACT_PATH) -> FastAPI:
    artifact_file = Path(artifact_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.artifact = (
            joblib.load(artifact_file) if artifact_file.is_file() else None
        )
        yield

    application = FastAPI(title="Customer Churn Prediction API", lifespan=lifespan)

    def get_artifact(request: Request) -> dict[str, Any]:
        artifact = getattr(request.app.state, "artifact", None)
        if artifact is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact is unavailable at {artifact_file}.",
            )
        return artifact

    @application.get("/health")
    def health(request: Request) -> dict[str, str]:
        if getattr(request.app.state, "artifact", None) is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model artifact is unavailable at {artifact_file}.",
            )
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        artifact = get_artifact(request)
        expected_columns = artifact["feature_columns"]
        rows = payload.records
        for index, row in enumerate(rows):
            if set(row) != set(expected_columns):
                missing = sorted(set(expected_columns) - set(row))
                extra = sorted(set(row) - set(expected_columns))
                raise HTTPException(
                    status_code=422,
                    detail={
                        "record_index": index,
                        "missing_features": missing,
                        "unexpected_features": extra,
                    },
                )
            for column in artifact["numeric_columns"]:
                value = row[column]
                if value is None:
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "record_index": index,
                            "feature": column,
                            "expected": "finite number or null",
                        },
                    )
                try:
                    is_finite = math.isfinite(value)
                except OverflowError:
                    is_finite = False
                if not is_finite:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "record_index": index,
                            "feature": column,
                            "expected": "finite number or null",
                        },
                    )
            for column in artifact["categorical_columns"]:
                if row[column] is not None and not isinstance(row[column], str):
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "record_index": index,
                            "feature": column,
                            "expected": "string or null",
                        },
                    )
        if payload.record_ids is not None and len(payload.record_ids) != len(rows):
            raise HTTPException(
                status_code=422,
                detail="record_ids must have one value for each record.",
            )

        frame = pd.DataFrame(rows, columns=expected_columns)
        probabilities = artifact["model"].predict_proba(frame)[:, 1]
        threshold = float(artifact["threshold"])
        ids = payload.record_ids or [None] * len(rows)
        return PredictResponse(
            predictions=[
                Prediction(
                    record_id=record_id,
                    churn_probability=float(probability),
                    predicted_churn=int(probability >= threshold),
                )
                for record_id, probability in zip(ids, probabilities, strict=True)
            ]
        )

    return application


artifact_environment_path = os.environ.get(
    "CHURN_MODEL_PATH", str(DEFAULT_ARTIFACT_PATH)
)
app = create_app(artifact_environment_path)
