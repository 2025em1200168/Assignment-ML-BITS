"""Dataset validation, leak-aware splitting, and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42


@dataclass(frozen=True)
class DataSplits:
    X_train: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    feature_columns: tuple[str, ...]


def normalize_numeric_features(
    frame: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Parse numeric CSV fields, treating whitespace-only values as missing."""
    normalized = frame.copy()
    for column in columns:
        values = normalized[column].astype("string").str.strip().replace("", pd.NA)
        normalized[column] = pd.to_numeric(values, errors="raise")
    return normalized


def load_dataset(
    path: str | Path,
    target_column: str = TARGET_COLUMN,
    id_column: str | None = ID_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load churn data and remove target/identifier from the feature matrix."""
    data = pd.read_csv(path)
    if target_column not in data.columns:
        raise ValueError(f"Dataset must contain target column {target_column!r}.")
    if data.empty:
        raise ValueError("Dataset must contain at least one row.")

    labels = data[target_column].astype("string").str.strip().str.casefold()
    label_map = {"yes": 1, "no": 0}
    unknown_labels = sorted(set(labels.dropna()) - set(label_map))
    if labels.isna().any() or unknown_labels:
        raise ValueError(
            f"{target_column!r} must contain only Yes/No labels; "
            f"found {unknown_labels or 'missing values'}."
        )
    y = labels.map(label_map).astype("int8").rename(target_column)
    X = data.drop(columns=[target_column]).copy()
    if id_column and id_column in X.columns:
        X = X.drop(columns=[id_column])
    if "TotalCharges" in X.columns:
        X = normalize_numeric_features(X, ["TotalCharges"])
    if X.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")
    if X.columns.duplicated().any():
        raise ValueError("Feature column names must be unique.")
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = RANDOM_STATE,
) -> DataSplits:
    """Create reproducible stratified 70/15/15 splits before fitting transforms."""
    counts = y.value_counts()
    if len(counts) != 2 or counts.min() < 6:
        raise ValueError(
            "A binary target with at least six examples from each class is "
            "required for a stratified train/validation/test split."
        )

    X_train, X_temporary, y_train, y_temporary = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
        stratify=y,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temporary,
        y_temporary,
        test_size=0.50,
        random_state=random_state,
        stratify=y_temporary,
    )
    return DataSplits(
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
        feature_columns=tuple(X.columns),
    )


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Construct transformations; fitting happens only inside model.fit(X_train)."""
    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column for column in X_train.columns if column not in numeric_columns
    ]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                        keep_empty_features=True,
                    ),
                ),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")
