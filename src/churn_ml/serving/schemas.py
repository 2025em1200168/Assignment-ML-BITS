"""Request and response models for online inference."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[dict[str, Any]] = Field(min_length=1, max_length=500)
    record_ids: list[str | int] | None = None


class Prediction(BaseModel):
    record_id: str | int | None
    churn_probability: float
    predicted_churn: int


class PredictResponse(BaseModel):
    predictions: list[Prediction]
