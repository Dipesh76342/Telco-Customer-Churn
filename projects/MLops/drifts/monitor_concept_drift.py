import os
import pandas as pd
from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import TargetDriftPreset

# ---------------- Paths ----------------
REFERENCE_FILE = "/home/kali/airflow/projects/MLops/data/telco_train_data.parquet"
CURRENT_FILE   = "/home/kali/airflow/projects/MLops/data/telco_test_data.parquet"
REPORT_FILE    = "/home/kali/airflow/projects/MLops/reports/concept_drift_report.html"
os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)

# ---------------- Load Data ----------------
reference = pd.read_parquet(REFERENCE_FILE)
current   = pd.read_parquet(CURRENT_FILE)

# ---------------- Coerce numeric ----------------
for df in [reference, current]:
    for col in ["TotalCharges", "MonthlyCharges", "tenure"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------------- Column Mapping ----------------
numeric_cols = [c for c in reference.select_dtypes(include=["int64", "float64"]).columns.tolist() if c != "churn_flag"]
categorical_cols = [c for c in reference.select_dtypes(include=["object"]).columns.tolist() if c != "churn_flag"]

column_mapping = ColumnMapping(
    target="churn_flag",
    numerical_features=numeric_cols,
    categorical_features=categorical_cols
)

# ---------------- Run Concept Drift Report ----------------
report = Report(metrics=[TargetDriftPreset()])
report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)
report.save_html(REPORT_FILE)

print(f"✅ Concept drift report generated: {REPORT_FILE}")
