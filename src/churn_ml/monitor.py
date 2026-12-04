"""Compare feature distributions with a reference dataset using PSI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn_ml.data_pipeline import load_dataset


PSI_ALERT_THRESHOLD = 0.20
EPSILON = 1e-6


def _numeric_psi(reference: pd.Series, current: pd.Series) -> float:
    reference_values = pd.to_numeric(reference, errors="coerce")
    current_values = pd.to_numeric(current, errors="coerce")
    quantiles = np.unique(
        reference_values.dropna().quantile(np.linspace(0.0, 1.0, 11)).to_numpy()
    )
    if quantiles.size == 1:
        value = float(quantiles[0])
        margin = max(abs(value) * 1e-6, 1e-6)
        edges = np.array([-np.inf, value - margin, value + margin, np.inf])
    else:
        internal_edges = quantiles[1:-1]
        if quantiles.size == 2:
            internal_edges = np.array([(quantiles[0] + quantiles[1]) / 2])
        edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))
        edges = np.unique(edges)

    reference_bins = pd.cut(reference_values, bins=edges, include_lowest=True)
    current_bins = pd.cut(current_values, bins=edges, include_lowest=True)
    labels = list(reference_bins.cat.categories) + ["__MISSING__"]
    reference_counts = reference_bins.astype("object").where(
        reference_values.notna(), "__MISSING__"
    ).value_counts().reindex(labels, fill_value=0)
    current_counts = current_bins.astype("object").where(
        current_values.notna(), "__MISSING__"
    ).value_counts().reindex(labels, fill_value=0)
    return _calculate_psi(reference_counts.to_numpy(), current_counts.to_numpy())


def _categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    reference_values = reference.astype("string").fillna("__MISSING__")
    current_values = current.astype("string").fillna("__MISSING__")
    categories = sorted(set(reference_values) | {"__MISSING__"})
    category_set = set(categories)
    reference_counts = reference_values.map(
        lambda value: value if value in category_set else "__OTHER__"
    ).value_counts()
    current_counts = current_values.map(
        lambda value: value if value in category_set else "__OTHER__"
    ).value_counts()
    categories.append("__OTHER__")
    return _calculate_psi(
        reference_counts.reindex(categories, fill_value=0).to_numpy(),
        current_counts.reindex(categories, fill_value=0).to_numpy(),
    )


def _calculate_psi(reference_counts: np.ndarray, current_counts: np.ndarray) -> float:
    reference_share = reference_counts / max(reference_counts.sum(), 1)
    current_share = current_counts / max(current_counts.sum(), 1)
    reference_share = np.clip(reference_share, EPSILON, None)
    current_share = np.clip(current_share, EPSILON, None)
    return float(
        np.sum((current_share - reference_share) * np.log(current_share / reference_share))
    )


def compute_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> dict[str, Any]:
    missing_columns = sorted(set(reference.columns) - set(current.columns))
    if missing_columns:
        raise ValueError(f"Current data is missing reference features: {missing_columns}")
    feature_scores: dict[str, float] = {}
    for column in reference.columns:
        if pd.api.types.is_numeric_dtype(reference[column]):
            score = _numeric_psi(reference[column], current[column])
        else:
            score = _categorical_psi(reference[column], current[column])
        feature_scores[column] = score
    alerts = [
        column
        for column, score in feature_scores.items()
        if score >= PSI_ALERT_THRESHOLD
    ]
    return {
        "method": "Population Stability Index",
        "alert_threshold": PSI_ALERT_THRESHOLD,
        "feature_psi": feature_scores,
        "features_to_investigate": alerts,
        "status": "investigate" if alerts else "within_threshold",
        "reference_rows": len(reference),
        "current_rows": len(current),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output")
    arguments = parser.parse_args()
    reference, _ = load_dataset(arguments.reference)
    current = pd.read_csv(arguments.current).drop(
        columns=["Churn", "customerID"], errors="ignore"
    )
    if tuple(reference.columns) != tuple(current.columns):
        raise ValueError("Reference and current datasets must have the same feature columns.")
    report = compute_drift(reference, current)
    rendered = json.dumps(report, indent=2)
    if arguments.output:
        output = Path(arguments.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
