"""Generate the consolidated BITS WILP assignment report as a PDF."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from churn_ml.data_pipeline import load_dataset


REPOSITORY_URL = "https://github.com/2025em1200168/Assignment-ML-BITS"
DATASET_URL = (
    "https://github.com/IBM/telco-customer-churn-on-icp4d/"
    "blob/master/data/Telco-Customer-Churn.csv"
)


def _styles() -> dict[str, ParagraphStyle]:
    defaults = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=defaults["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=27,
            textColor=colors.HexColor("#15324B"),
            alignment=TA_CENTER,
            spaceAfter=8 * mm,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=defaults["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#38566F"),
            alignment=TA_CENTER,
            spaceAfter=5 * mm,
        ),
        "heading": ParagraphStyle(
            "SectionHeading",
            parent=defaults["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            textColor=colors.HexColor("#15324B"),
            spaceAfter=4 * mm,
        ),
        "subheading": ParagraphStyle(
            "SubHeading",
            parent=defaults["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=colors.HexColor("#1F6A83"),
            spaceBefore=2 * mm,
            spaceAfter=1.5 * mm,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=defaults["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            alignment=TA_LEFT,
            spaceAfter=2.2 * mm,
        ),
        "small": ParagraphStyle(
            "SmallBody",
            parent=defaults["BodyText"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=10,
            spaceAfter=1.5 * mm,
        ),
        "table": ParagraphStyle(
            "TableCell",
            parent=defaults["BodyText"],
            fontName="Helvetica",
            fontSize=7.7,
            leading=9.5,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=defaults["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.7,
            leading=9.5,
            textColor=colors.white,
        ),
        "center": ParagraphStyle(
            "Centered",
            parent=defaults["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            alignment=TA_CENTER,
        ),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def _table(
    rows: list[list[str]],
    widths: list[float],
    styles: dict[str, ParagraphStyle],
    *,
    header: bool = True,
) -> Table:
    rendered = []
    for row_index, row in enumerate(rows):
        paragraph_style = styles["table_header"] if header and row_index == 0 else styles["table"]
        rendered.append([_p(str(value), paragraph_style) for value in row])
    table = Table(rendered, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CCD7DF")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F6A83")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")]),
            ]
        )
    else:
        commands.append(
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#F2F6F8")])
        )
    table.setStyle(TableStyle(commands))
    return table


def _footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CCD7DF"))
    canvas.line(18 * mm, 14 * mm, 192 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#607585"))
    canvas.drawString(18 * mm, 9 * mm, "BITS WILP | Mini Production ML System")
    canvas.drawRightString(192 * mm, 9 * mm, f"Page {document.page}")
    canvas.restoreState()


def _number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        result = json.load(file)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result


def generate_report(
    data_path: str | Path,
    metrics_path: str | Path,
    benchmark_path: str | Path,
    batch_benchmark_path: str | Path,
    output_path: str | Path,
) -> Path:
    data_file = Path(data_path)
    metrics = _load_json(Path(metrics_path))
    benchmark = _load_json(Path(benchmark_path))
    batch_benchmark = _load_json(Path(batch_benchmark_path))
    features, target = load_dataset(data_file)
    model_metrics = metrics["test_metrics"]["class_weighted_random_forest"]
    baseline = metrics["test_metrics"]["prior_dummy"]
    split = metrics["split"]
    threshold = metrics["threshold_selection"]["threshold"]
    positive_count = int(target.sum())
    negative_count = len(target) - positive_count
    charge_missing = (
        int(features["TotalCharges"].isna().sum())
        if "TotalCharges" in features.columns
        else 0
    )
    dataset_hash = hashlib.sha256(data_file.read_bytes()).hexdigest()

    package_names = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "fastapi",
        "pydantic",
        "uvicorn",
        "joblib",
    ]
    packages = ", ".join(
        f"{package} {importlib.metadata.version(package)}"
        for package in package_names
    )

    styles = _styles()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="BITS WILP Mini Production ML System",
        author="BharathKona ML Assignment",
    )
    story: list[Any] = []
    usable_width = A4[0] - 36 * mm

    story.extend(
        [
            Spacer(1, 13 * mm),
            _p("BITS PILANI - WILP", styles["subtitle"]),
            _p("Design &amp; Build a Mini Production ML System", styles["title"]),
            _p("Customer Churn Prediction | End-to-End ML Engineering", styles["subtitle"]),
            Spacer(1, 4 * mm),
            _p("<b>Student:</b> BharathKona ML Assignment", styles["center"]),
            _p("<b>Student ID:</b> 2025em1200168", styles["center"]),
            _p("<b>Course:</b> MSc / Post-Graduate / Executive ML Model Engineering", styles["center"]),
            _p(f"<b>Report date:</b> {date.today().strftime('%d %B %Y')}", styles["center"]),
            Spacer(1, 5 * mm),
            _p(
                f'<b>Public code repository:</b> <link href="{REPOSITORY_URL}" '
                f'color="#087CA7">{REPOSITORY_URL}</link>',
                styles["center"],
            ),
            Spacer(1, 8 * mm),
            _p("Executive summary", styles["heading"]),
            _p(
                "This project estimates whether a telecom subscriber will churn so a retention "
                "team can prioritize outreach. It delivers a reproducible training pipeline, "
                "versioned model artifact, batch scorer, FastAPI service, held-out evaluation, "
                "latency benchmark, and PSI-based feature drift monitor. The score is a risk "
                "ranking aid, not a causal estimate of whether an intervention will prevent churn.",
                styles["body"],
            ),
            _p("System flow", styles["subheading"]),
            _table(
                [
                    ["Data and split", "Train-only pipeline", "Deployable scoring"],
                    [
                        "IBM CSV -> validate target -> stratified 70/15/15 split",
                        "Median imputation + one-hot encoding + class-weighted Random Forest",
                        "joblib artifact -> FastAPI /predict or batch CSV CLI",
                    ],
                ],
                [usable_width * 0.31, usable_width * 0.35, usable_width * 0.34],
                styles,
            ),
            Spacer(1, 4 * mm),
            _p(
                f"On {len(target):,} records, the held-out model achieved PR-AUC "
                f"{_number(model_metrics['pr_auc'])}, recall "
                f"{_number(model_metrics['recall'])}, and F1 "
                f"{_number(model_metrics['f1'])} at a threshold selected on validation data. "
                "The full test metrics and operational constraints follow.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("1. Problem formulation, ingestion and split", styles["heading"]),
            _p(
                "<b>Business objective.</b> Rank active subscribers by estimated churn risk "
                "before the next billing cycle so a retention team can prioritize limited "
                "outreach capacity. A positive prediction means the observed target is churn. "
                "No intervention outcome or causal effect is modeled.",
                styles["body"],
            ),
            _p(
                "<b>Inputs and target.</b> The IBM Telco Customer Churn sample has 7,043 rows, "
                f"{len(features.columns)} candidate features after dropping customerID, and a "
                f"binary Churn label: {positive_count:,} Yes ({positive_count / len(target):.1%}) "
                f"and {negative_count:,} No. Features cover tenure, billing, contract and "
                "subscribed services. customerID is retained only as an output record ID.",
                styles["body"],
            ),
            _p("Partitioning strategy", styles["subheading"]),
            _table(
                [
                    ["Partition", "Rows", "Positive share"],
                    [
                        "Train",
                        f"{split['train_rows']:,}",
                        f"{metrics['positive_rate']['train']:.1%}",
                    ],
                    [
                        "Validation",
                        f"{split['validation_rows']:,}",
                        f"{metrics['positive_rate']['validation']:.1%}",
                    ],
                    [
                        "Test",
                        f"{split['test_rows']:,}",
                        f"{metrics['positive_rate']['test']:.1%}",
                    ],
                ],
                [usable_width * 0.34, usable_width * 0.26, usable_width * 0.40],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                "A deterministic, stratified 70/15/15 split (random_state=42) is appropriate "
                "for this cross-sectional sample because it contains no observation date or "
                "reliable temporal ordering. Each partition preserves the class share. If a "
                "dated production cohort becomes available, validation must be repeated with "
                "time cutoffs before deployment.",
                styles["body"],
            ),
            _p("Leakage safeguards", styles["subheading"]),
            _p(
                "The target and customerID are removed before modeling. The training split alone "
                "fits the numeric median imputer, categorical constant imputer, OneHotEncoder, "
                "and classifier; validation and test are only transformed. The F1 decision "
                "threshold is selected using validation probabilities. The test split is used "
                "once for final reporting. The raw `TotalCharges` values contain whitespace-only "
                f"entries ({charge_missing:,}); these are parsed as missing numeric values and "
                "imputed by the training-fitted median.",
                styles["body"],
            ),
            _p(
                f"Data source: <link href=\"{DATASET_URL}\" color=\"#087CA7\">IBM Telco "
                "Customer Churn sample</link>. The source repository includes an Apache-2.0 "
                "license. Raw data is excluded from Git; dataset SHA-256: "
                f"{dataset_hash}.",
                styles["small"],
            ),
            PageBreak(),
        ]
    )

    confusion = model_metrics["confusion_matrix"]
    story.extend(
        [
            _p("2. Preprocessing, baseline and model engineering", styles["heading"]),
            _p(
                "<b>Preprocessing.</b> Numeric fields use median imputation. Categorical fields "
                "use a constant missing-value token and one-hot encoding with unseen categories "
                "ignored. The trained preprocessing and estimator are serialized together as a "
                "single joblib artifact, so training and serving use the same transformations.",
                styles["body"],
            ),
            _p(
                "<b>Model and imbalance handling.</b> A 200-tree RandomForestClassifier uses "
                "`class_weight=\"balanced_subsample\"` and a fixed random seed. Churn is 26.5% "
                "of this sample: imbalanced, but not an extreme sub-1% fraud distribution. "
                "Weighted loss is used instead of naive oversampling. A prior-only "
                "DummyClassifier is the interpretable reference.",
                styles["body"],
            ),
            _p("Held-out test metrics", styles["subheading"]),
            _table(
                [
                    ["Metric", "Prior-only baseline", "Weighted Random Forest"],
                    ["PR-AUC / Average Precision", _number(baseline["pr_auc"]), _number(model_metrics["pr_auc"])],
                    ["ROC-AUC", _number(baseline["roc_auc"]), _number(model_metrics["roc_auc"])],
                    ["Precision at selected threshold", _number(baseline["precision"]), _number(model_metrics["precision"])],
                    ["Recall at selected threshold", _number(baseline["recall"]), _number(model_metrics["recall"])],
                    ["F1 / Macro-F1", f"{_number(baseline['f1'])} / {_number(baseline['f1_macro'])}", f"{_number(model_metrics['f1'])} / {_number(model_metrics['f1_macro'])}"],
                ],
                [usable_width * 0.43, usable_width * 0.27, usable_width * 0.30],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                f"Validation maximized positive-class F1 and selected threshold "
                f"{threshold:.3f}. At that fixed threshold, the test confusion matrix "
                f"(actual rows No/Yes, predicted columns No/Yes) is "
                f"[[{confusion[0][0]}, {confusion[0][1]}], "
                f"[{confusion[1][0]}, {confusion[1][1]}]].",
                styles["body"],
            ),
            _p(
                "PR-AUC is emphasized because it summarizes precision/recall trade-offs and "
                "uses the positive-class prevalence as a meaningful baseline. Recall matters "
                "because missed churners are not offered retention outreach; precision matters "
                "because outreach has a cost. The model improves PR-AUC over the prior baseline "
                "and recovers 208 of 281 test churners, with 175 false positives. Threshold "
                "choice should ultimately reflect measured campaign capacity and economics.",
                styles["body"],
            ),
            _p(
                "The public dataset is a single sample without time or intervention data. These "
                "metrics estimate performance only under a similar sampling distribution; they "
                "do not establish future-period generalization or business uplift.",
                styles["small"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("3. Production architecture and inference interfaces", styles["heading"]),
            _p("Artifact and data flow", styles["subheading"]),
            _table(
                [
                    ["Stage", "Implementation contract"],
                    ["Training", "CSV validation -> deterministic split -> train-fitted ColumnTransformer + classifier"],
                    ["Artifact", "artifacts/churn_model.joblib: pipeline, threshold, feature/type metadata, target and ID names"],
                    ["Online", "POST /predict accepts 1-500 records and optional record_ids; returns probability and binary decision"],
                    ["Batch", "predict_batch reads CSV, validates columns, normalizes numeric strings/blanks and writes record IDs + scores"],
                    ["Readiness", "GET /health returns 200 when artifact loads; missing artifact returns 503"],
                ],
                [usable_width * 0.22, usable_width * 0.78],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                "The service is decoupled from training: it loads the serialized artifact at "
                "startup and applies the same fitted pipeline for each request. Request payloads "
                "must provide every trained feature exactly once. Pydantic rejects extra top-level "
                "fields and empty/oversized batches; the endpoint returns 422 for missing or "
                "unexpected features and incompatible value types. IDs are optional, but when "
                "provided their count must match the record count.",
                styles["body"],
            ),
            _p(
                "Operational run commands from the repository root:",
                styles["subheading"],
            ),
            _table(
                [
                    ["Purpose", "Command"],
                    ["Train", "python -m churn_ml.train --data data/raw/Telco-Customer-Churn.csv"],
                    ["API", "uvicorn churn_ml.serving.app:app --host 127.0.0.1 --port 8000"],
                    ["Batch", "python -m churn_ml.serving.predict_batch --input data/new_customers.csv --output reports/predictions.csv"],
                    ["Health", "curl.exe http://127.0.0.1:8000/health"],
                ],
                [usable_width * 0.20, usable_width * 0.80],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                "Missing feature values are accepted and imputed; unseen categories are safely "
                "ignored by the fitted encoder. Numeric API fields must be finite JSON numbers "
                "or null, and categorical fields must be strings or null. Extreme finite numeric "
                "values are scored without clipping; such inputs should be flagged for data "
                "quality review because the model was not calibrated for extrapolation.",
                styles["body"],
            ),
            _p(
                "If the model artifact is missing or cannot be loaded, readiness/inference fails "
                "rather than returning a fabricated score. Malformed requests fail with 422. "
                "Unexpected scoring exceptions surface as server errors; callers should retry "
                "with backoff or route records to a human-reviewed batch process.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("4. Empirical profiling and edge cases", styles["heading"]),
            _p("Online REST benchmark", styles["subheading"]),
            _table(
                [
                    ["Measurement", "Observed"],
                    ["Requests / warm-up", f"{benchmark['requests']} / {benchmark['warmup_requests']}"],
                    ["p50 request latency", f"{benchmark['p50_latency_ms']:.2f} ms"],
                    ["p95 request latency", f"{benchmark['p95_latency_ms']:.2f} ms"],
                    ["p99 request latency", f"{benchmark['p99_latency_ms']:.2f} ms"],
                    ["Sequential request throughput", f"{benchmark['throughput_requests_per_second']:.2f} requests/s"],
                ],
                [usable_width * 0.52, usable_width * 0.48],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                f"Measured on {platform.platform()}, Python {sys.version.split()[0]}, using "
                f"{packages}. The benchmark warmed the local API with "
                f"{benchmark['warmup_requests']} requests, then sent "
                f"{benchmark['requests']} sequential single-record requests to loopback. "
                "Latency includes client-side JSON serialization, HTTP transport and model "
                "scoring. It excludes network transit and does not model concurrent production "
                "traffic; results are a local baseline, not a service-level guarantee.",
                styles["body"],
            ),
            _p("Batch path", styles["subheading"]),
            _p(
                f"A separate batch benchmark scored {batch_benchmark['records']:,} feature rows "
                f"and wrote a CSV containing the record ID, churn probability and predicted "
                f"class. Wall time was {batch_benchmark['wall_time_seconds']:.3f} seconds "
                f"({batch_benchmark['records_per_second']:.1f} records/s), including artifact "
                "load, CSV I/O, scoring and output writing. It excludes Python process startup. "
                "Re-run on the target machine before using this as a capacity estimate.",
                styles["body"],
            ),
            _p("Robustness checks", styles["subheading"]),
            _table(
                [
                    ["Case", "Observed behavior"],
                    ["Missing numeric/categorical values", "Accepted; training-fitted imputers handle them"],
                    ["Unseen category", "Accepted; OneHotEncoder ignores unknown category"],
                    ["Extreme finite number", "Accepted and scored; no silent clipping"],
                    ["Missing/extra feature or wrong value type", "422 validation response"],
                    ["Absent artifact", "503 readiness / inference response"],
                    ["Batch numeric whitespace", "Normalized to missing; other invalid numeric strings fail explicitly"],
                ],
                [usable_width * 0.40, usable_width * 0.60],
                styles,
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("5. Monitoring, reliability and retraining policy", styles["heading"]),
            _p(
                "The repository implements a reference-vs-current Population Stability Index "
                "(PSI) monitor. Numeric features are binned using reference-period quantiles; "
                "categorical features are compared against reference categories, with unseen "
                "values collected as OTHER. Missing values are tracked as a separate bin. The "
                "command writes per-feature PSI, row counts, status and the list of features "
                "requiring investigation.",
                styles["body"],
            ),
            _p("Proposed operating thresholds", styles["subheading"]),
            _table(
                [
                    ["Signal", "Threshold and response"],
                    ["Feature drift", "PSI >= 0.20: investigate the affected feature, schema changes and source systems; compare by segment and time."],
                    ["Request latency", "p95 > 150 ms for 5 minutes: inspect model/service resource use and queueing; scale or reduce batch size if needed."],
                    ["Service errors", "5xx > 1% over a 5-minute window: page the owner, inspect logs, and disable/revert a bad artifact if necessary."],
                    ["Model quality", "After labels mature, retrain evaluation if PR-AUC drops >10% relative to the 0.659 test baseline for two consecutive labeled windows; require human approval before rollout."],
                ],
                [usable_width * 0.24, usable_width * 0.76],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p(
                "Log request timestamp, route, status code, latency, record count, artifact "
                "version, validation failure reason, prediction volume and score distribution. "
                "Do not log raw customer identifiers or full feature payloads by default. Export "
                "request counters/latency histograms to the deployment monitoring stack; the "
                "local API is intentionally lightweight, while benchmark.py measures latency "
                "and monitor.py computes feature PSI.",
                styles["body"],
            ),
            _p(
                "PSI is an investigation trigger, not proof of quality loss and not an automatic "
                "retraining command. Monitor label delay and cohort quality; compare PR-AUC, "
                "recall and calibration on a matured, time-based labeled window. Retraining uses "
                "a fresh training-only preprocessing fit and a forward temporal evaluation when "
                "timestamps are available. Promote an artifact only after review and regression "
                "tests.",
                styles["body"],
            ),
            _p("Failure handling", styles["subheading"]),
            _p(
                "Malformed payloads receive HTTP 422, and an unavailable model receives HTTP 503. "
                "Scoring failures do not fall back to a majority-class or prior prediction, which "
                "could be mistaken for a valid risk assessment. The caller should apply bounded "
                "retry with backoff; unresolved records go to a human-reviewed batch queue. "
                "Provide a last-known-good artifact rollback in a deployed environment.",
                styles["body"],
            ),
            PageBreak(),
        ]
    )

    story.extend(
        [
            _p("6. Reproducibility, code proof and limitations", styles["heading"]),
            _p(
                f'<b>Public Git repository:</b> <link href="{REPOSITORY_URL}" '
                f'color="#087CA7">{REPOSITORY_URL}</link>',
                styles["body"],
            ),
            _p(
                "The repository contains training, evaluation, monitoring, batch and REST "
                "serving code, tests, pinned requirements and run instructions. Raw customer "
                "data and generated model files are excluded; download the cited public dataset "
                "into data/raw before reproducing the run.",
                styles["body"],
            ),
            _p("Reproduction commands (PowerShell)", styles["subheading"]),
            _table(
                [
                    ["Step", "Command"],
                    ["Install", "python -m venv .venv; .\\.venv\\Scripts\\Activate.ps1; python -m pip install -r requirements.txt; python -m pip install -e . --no-deps"],
                    ["Test", "python -m unittest discover -s tests -v"],
                    ["Train and evaluate", "python -m churn_ml.train --data data/raw/Telco-Customer-Churn.csv; python -m churn_ml.evaluate --data data/raw/Telco-Customer-Churn.csv"],
                    ["Drift", "python -m churn_ml.monitor --reference data/raw/Telco-Customer-Churn.csv --current data/new_customers.csv --output reports/drift.json"],
                ],
                [usable_width * 0.22, usable_width * 0.78],
                styles,
            ),
            Spacer(1, 3 * mm),
            _p("Sources and limitations", styles["subheading"]),
            _p(
                f"Dataset: <link href=\"{DATASET_URL}\" color=\"#087CA7\">IBM Telco Customer "
                "Churn CSV</link>; Apache-2.0 license file is present in its source repository. "
                "The model is an academic baseline, not a validated production retention policy. "
                "The static sample lacks event dates, intervention outcomes, and prospective "
                "validation; class-weighted probabilities may not be calibrated. Threshold and "
                "monitoring limits are starting points to validate with business owners.",
                styles["small"],
            ),
            _p(
                "<b>Submission check:</b> The clickable repository URL is shown on this title "
                "page and in Section 6. Publish the local source changes to that public "
                "repository before submission so the linked code proof matches this report.",
                styles["small"],
            ),
        ]
    )
    document.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Telco-Customer-Churn.csv")
    parser.add_argument("--metrics", default="reports/test_metrics.json")
    parser.add_argument("--benchmark", default="reports/api_benchmark.json")
    parser.add_argument(
        "--batch-benchmark",
        default="reports/batch_benchmark.json",
    )
    parser.add_argument(
        "--output",
        default=(
            "reports/MLME_Assignment_2025em1200168_"
            "BharathKona_ML_Assignment.pdf"
        ),
    )
    arguments = parser.parse_args()
    output = generate_report(
        arguments.data,
        arguments.metrics,
        arguments.benchmark,
        arguments.batch_benchmark,
        arguments.output,
    )
    print(f"Generated assignment report: {output}")


if __name__ == "__main__":
    main()
