"""
config.py
=========
A single source of truth for paths, column groups, and hyper-parameters.

This project runs on the real **IBM Telco Customer Churn** dataset
(`data/telco_churn.csv`, 7,043 customers, 21 columns). Centralising every column
name and path here means renaming a feature or moving a folder is a one-line
change instead of a hunt across five scripts.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Project paths -----------------------------------------------------------
# `parents[1]` walks up from src/config.py to the repo root, so every path is
# absolute and independent of the directory you launch from.
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"     # the raw Kaggle CSV
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"   # the fitted sklearn Pipeline
METADATA_PATH = MODEL_DIR / "model_metadata.json"  # metrics + feature list

# --- The target we are predicting -------------------------------------------
# In the raw CSV this is the "Churn" column with values "Yes"/"No"; the loader
# (src/data.py) converts it to a 1/0 integer named "churn".
TARGET = "churn"
RAW_TARGET = "Churn"

# --- Columns that carry NO predictive signal and must be dropped ------------
# customerID is a unique key; leaving it in would let a model "memorise" rows.
ID_COLUMNS = ["customerID"]

# --- Feature groups ----------------------------------------------------------
# Split by type because numeric and categorical columns need different
# preprocessing (scaling vs one-hot encoding). Listing them explicitly makes the
# contract with the API crystal clear and avoids surprises from dtype inference.
NUMERIC_FEATURES = [
    "tenure",          # months the customer has stayed
    "MonthlyCharges",  # current monthly bill
    "TotalCharges",    # lifetime charges (cleaned: 11 blank rows -> 0)
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",     # already 0/1, but treated as a category (two levels)
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Convenience: everything the model actually consumes.
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --- Train / test split + reproducibility -----------------------------------
TEST_SIZE = 0.20
RANDOM_STATE = 42  # reused everywhere so results are deterministic

# CV_FOLDS and SEARCH_ITERS can be overridden by environment variables, handy
# for a fast CI smoke-test (small) vs a thorough real run (defaults). Example:
#   CV_FOLDS=3 SEARCH_ITERS=6 python -m src.train
CV_FOLDS = int(os.getenv("CV_FOLDS", "5"))           # folds for CV search
SEARCH_ITERS = int(os.getenv("SEARCH_ITERS", "25"))  # RandomizedSearchCV samples
