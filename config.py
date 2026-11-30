"""Central configuration for the PredictIQ project.

Keeping these values in one place makes the pipeline reproducible and
easy to retune without hunting through multiple modules.
"""

from __future__ import annotations

import pathlib

# --- Paths ---
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "customer_churn.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODEL_PIPELINE_PATH = MODELS_DIR / "model_pipeline.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Data ---
ID_COLUMN = "customer_id"
TARGET_COLUMN = "churn"
POSITIVE_LABEL = "Yes"  # the class we are predicting ("will churn")

NUMERICAL_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_support_calls",
    "avg_monthly_gb_usage",
]

CATEGORICAL_FEATURES = [
    "contract_type",
    "internet_service",
    "payment_method",
    "paperless_billing",
    "senior_citizen",
    "partner",
    "dependents",
    "tech_support",
    "online_security",
    "streaming_tv",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# --- Train/test split ---
TEST_SIZE = 0.2

# --- Model selection metric ---
# Accuracy alone is misleading under class imbalance, so the final model
# is selected by F1-score on the positive ("churn") class.
SELECTION_METRIC = "f1"
