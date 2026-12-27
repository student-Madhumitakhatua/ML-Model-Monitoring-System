"""Central configuration and statistical thresholds for model monitoring."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
CURRENT_DIR = DATA_DIR / "current"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

REFERENCE_DATA_PATH = REFERENCE_DIR / "reference_data.csv"
HOLDOUT_DATA_PATH = REFERENCE_DIR / "holdout_pool.csv"
MODEL_PATH = MODELS_DIR / "breast_cancer_model.pkl"
BASELINE_METRICS_PATH = REPORTS_DIR / "baseline_metrics.json"

DRIFT_REPORT_PATH = REPORTS_DIR / "drift_report.csv"
PERFORMANCE_REPORT_PATH = REPORTS_DIR / "performance_report.csv"
VALIDATION_REPORT_PATH = REPORTS_DIR / "validation_report.json"
RETRAINING_REPORT_PATH = REPORTS_DIR / "retraining_recommendations.json"
ALERTS_REPORT_PATH = REPORTS_DIR / "alerts.json"
HTML_REPORT_PATH = REPORTS_DIR / "monitoring_report.html"
LOG_FILE_PATH = LOGS_DIR / "monitoring.log"

# Data validation thresholds
MAX_MISSING_RATIO = 0.05         # Warn/fail if > 5% nulls in any feature

TARGET_COLUMN = "target"
RANDOM_STATE = 42

# Statistical drift thresholds
PSI_BINS = 10
PSI_EPSILON = 1e-6
PSI_WARNING_THRESHOLD = 0.10     # Moderate distribution shift
PSI_DRIFT_THRESHOLD = 0.20       # Significant distribution shift
KS_ALPHA = 0.05                  # Significance level for two-sample KS test
DATASET_DRIFT_SHARE_THRESHOLD = 0.30  # Flag batch if >= 30% of features drift
DATASET_WARN_SHARE_THRESHOLD = 0.15   # Warn if >= 15% of features drift

# Prediction drift thresholds (PSI on predicted positive-class probability)
PRED_DRIFT_WARNING_THRESHOLD = 0.10
PRED_DRIFT_CRITICAL_THRESHOLD = 0.20

# Model performance thresholds
ACCURACY_MIN_THRESHOLD = 0.90
ACCURACY_DROP_THRESHOLD = 0.05   # Flag if accuracy drops >= 5 percentage points vs baseline
F1_MIN_THRESHOLD = 0.88
RECALL_MIN_THRESHOLD = 0.88

# Batch definitions
BATCH_FILES = [
    ("batch_1_no_drift", CURRENT_DIR / "batch_1_no_drift.csv", "No Drift (i.i.d. unseen data)", "2026-10-01"),
    ("batch_2_drift", CURRENT_DIR / "batch_2_drift.csv", "Moderate-High Covariate Drift", "2026-11-01"),
    ("batch_3_severe_drift", CURRENT_DIR / "batch_3_severe_drift.csv", "Severe Domain & Sensor Drift", "2026-12-01"),
]
