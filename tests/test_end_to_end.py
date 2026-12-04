from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from churn_ml.data_pipeline import load_dataset, split_dataset
from churn_ml.serving.app import create_app
from churn_ml.train import run_training


class ChurnSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        rows = []
        for index in range(80):
            churn = "Yes" if index % 4 == 0 else "No"
            rows.append(
                {
                    "customerID": f"customer-{index}",
                    "tenure": index,
                    "MonthlyCharges": float(20 + index),
                    "Contract": "Month-to-month" if index % 3 else "Two year",
                    "OptionalFeature": None if index % 10 == 0 else "enabled",
                    "Churn": churn,
                }
            )
        self.dataset = self.root / "sample.csv"
        pd.DataFrame(rows).to_csv(self.dataset, index=False)
        self.artifact = self.root / "artifacts" / "model.joblib"
        self.metrics = self.root / "reports" / "metrics.json"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_stratified_splits_exclude_target_and_identifier(self) -> None:
        features, target = load_dataset(self.dataset)
        splits = split_dataset(features, target)
        self.assertNotIn("Churn", splits.feature_columns)
        self.assertNotIn("customerID", splits.feature_columns)
        self.assertEqual(len(splits.X_train) + len(splits.X_validation) + len(splits.X_test), 80)
        self.assertEqual(set(splits.y_train.unique()), {0, 1})

    def test_api_scores_valid_rows_and_rejects_bad_schema(self) -> None:
        run_training(self.dataset, self.artifact, self.metrics)
        app = create_app(self.artifact)
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            payload = {
                "records": [
                    {
                        "tenure": 12,
                        "MonthlyCharges": 55.0,
                        "Contract": "Unseen contract",
                        "OptionalFeature": None,
                    },
                    {
                        "tenure": None,
                        "MonthlyCharges": 1_000_000.0,
                        "Contract": "Another unseen contract",
                        "OptionalFeature": "enabled",
                    },
                ],
                "record_ids": ["new-customer", "edge-case"],
            }
            response = client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 200)
            prediction = response.json()["predictions"][0]
            self.assertEqual(prediction["record_id"], "new-customer")
            self.assertGreaterEqual(prediction["churn_probability"], 0)
            self.assertLessEqual(prediction["churn_probability"], 1)
            self.assertEqual(
                response.json()["predictions"][1]["record_id"], "edge-case"
            )

            malformed = client.post("/predict", json={"records": [{"tenure": 12}]})
            self.assertEqual(malformed.status_code, 422)

    def test_api_reports_not_ready_without_artifact(self) -> None:
        app = create_app(self.root / "missing.joblib")
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").status_code, 503)


if __name__ == "__main__":
    unittest.main()
