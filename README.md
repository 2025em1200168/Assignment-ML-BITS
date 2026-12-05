# Assignment-ML-BITS

## Mini production ML system: customer churn

This repository contains a reproducible implementation for the BITS Pilani
WILP ML Model Engineering assignment. It demonstrates a leak-aware churn
workflow: stratified train/validation/test splits, preprocessing fitted inside
the training pipeline, class-weighted model training, validation-only
threshold selection, serialized inference artifacts, batch and REST serving,
profiling, and a feature-drift report.

**Public repository:** https://github.com/2025em1200168/Assignment-ML-BITS

**Objective:** estimate whether a subscriber will churn, to support
prioritization of retention outreach. The intended interface supports both
online single-record scoring and vectorized batch scoring. The output is a
probability plus a validation-selected classification at a chosen threshold;
it is not a causal estimate of intervention impact.

## 1. Dataset

Use IBM's public [Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data),
download `Telco-Customer-Churn.csv`, and place it at
`data/raw/Telco-Customer-Churn.csv`. The source repository includes an
Apache-2.0 license. The CSV must contain a `Churn` column whose labels are
`Yes` and `No`. `customerID` is excluded from model features. Whitespace-only
`TotalCharges` values are converted to missing numeric values and imputed by
the training-fitted median imputer. Raw data is intentionally not committed.

You can use a different open-access churn dataset by supplying its CSV path,
provided it has a binary `Churn` target column encoded as `Yes`/`No`; document
the source, license, feature definitions, and any adaptations in your report.

## 2. Environment

Python 3.11 or later is required by the pinned dependencies.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 3. Train and evaluate

```powershell
python -m churn_ml.train --data data/raw/Telco-Customer-Churn.csv
python -m churn_ml.evaluate --data data/raw/Telco-Customer-Churn.csv
```

Both commands make the same deterministic, stratified 70/15/15 partition.
Only the training partition fits imputers, encoders, and the model. A
class-weighted random forest is compared with a prior-only dummy baseline.
The decision threshold is selected on validation data by positive-class F1;
the test partition is reserved for final evaluation. PR-AUC is reported
because churn labels may be imbalanced. Review the assumptions and choose
metrics and a threshold that make sense for your business objective.

The training command writes:

- `artifacts/churn_model.joblib` — fitted preprocessing/model pipeline and
  validation-selected threshold.
- `reports/test_metrics.json` — test-set metrics for both models.

These are generated files and are not committed by default.

## 4. Monitoring and reliability

Log request latency, request count, validation failures, server errors, and
prediction volumes. Investigate persistent p95 latency above the service
objective, a sustained increase in 5xx responses, or any PSI alert. A PSI
alert starts an investigation; compare labeled outcomes and model quality
before deciding whether to retrain. Do not retrain automatically from feature
drift alone.

Malformed payloads receive a 422 response, and an unavailable artifact returns
503 rather than a fabricated prediction. If the scoring service is unhealthy,
queue/retry the scoring request or route it to a human-reviewed batch process;
do not use a default churn score as a silent substitute.

## 5. Inference

### Batch

```powershell
python -m churn_ml.serving.predict_batch `
  --input data/new_customers.csv `
  --output reports/predictions.csv
```

The input CSV must contain exactly the feature columns used for training, and
may include `customerID`. It must not include the `Churn` target. The output
retains `customerID` when present and adds the predicted class and churn
probability.

### REST API

Start the service after training:

```powershell
uvicorn churn_ml.serving.app:app --host 127.0.0.1 --port 8000
```

Check readiness:

```powershell
curl.exe http://127.0.0.1:8000/health
```

`/predict` accepts a JSON object with `records`, a non-empty list of feature
objects. Each object must provide exactly the trained feature columns. Missing
feature values are allowed and imputed; unseen categories are ignored by the
fitted encoder. Invalid schemas receive a clear 422 response. If the artifact
is missing, readiness and inference return 503.

## 6. Benchmark and drift

With the API running and after training:

```powershell
python -m churn_ml.serving.benchmark `
  --input data/raw/Telco-Customer-Churn.csv `
  --requests 100 `
  --url http://127.0.0.1:8000/predict `
  --output reports/api_benchmark.json
python -m churn_ml.serving.benchmark_batch `
  --input data/raw/Telco-Customer-Churn.csv `
  --artifact artifacts/churn_model.joblib `
  --output reports/batch_benchmark.json
```

The benchmark sends one record per HTTP request and reports p50/p95/p99
latency and throughput. Record the machine, software versions, warm-up
procedure, request count, and measured output in your report.

Compare a labeled reference-period feature CSV to a later scoring-period CSV:

```powershell
python -m churn_ml.monitor `
  --reference data/raw/Telco-Customer-Churn.csv `
  --current data/new_customers.csv `
  --output reports/drift.json
```

The monitor computes per-feature PSI, using reference quantile bins for
numeric features and reference categories for categorical features. PSI >=
0.20 is a configurable investigation alert, not proof of model degradation or
an automatic retraining trigger. Define an operational response and validate
thresholds against your data before relying on them.

## 7. Generate the consolidated PDF

After training and running the API benchmark, generate the single report:

```powershell
python -m churn_ml.report `
  --data data/raw/Telco-Customer-Churn.csv `
  --metrics reports/test_metrics.json `
  --benchmark reports/api_benchmark.json `
  --batch-benchmark reports/batch_benchmark.json `
  --output reports/MLME_Assignment_2025em1200168_BharathKona_ML_Assignment.pdf
```

The report includes the actual split/model metrics, system benchmark, data
checksum, architecture, monitoring plan, source citation, and clickable code
repository links on the title page and in Section 6.

## 8. Repository link

**GitHub:** [https://github.com/2025em1200168/Assignment-ML-BITS](https://github.com/2025em1200168/Assignment-ML-BITS)

Include this clickable link on the PDF title page and again in Section 6, as
required by the assignment.

## 9. Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
