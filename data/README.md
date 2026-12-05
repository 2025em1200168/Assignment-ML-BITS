# Data

Download `Telco-Customer-Churn.csv` from the
[IBM Telco Customer Churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data)
and place it at `raw/Telco-Customer-Churn.csv`. The source repository contains
an Apache-2.0 license. Do not commit the raw data. The training pipeline
converts whitespace-only `TotalCharges` values to missing numeric values and
imputes them using the training partition only.
