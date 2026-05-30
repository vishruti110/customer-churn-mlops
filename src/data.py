"""
data.py
=======
Loads and CLEANS the real IBM Telco Customer Churn dataset, then produces a
stratified train/test split. Kept small and pure so it is easy to unit-test and
reuse from notebooks, training, and the API.

The Telco dataset has two well-known quirks this module handles:
  1. `TotalCharges` is stored as text and contains 11 blank values (all for
     brand-new customers with tenure 0, who have never been billed).
  2. The target `Churn` is "Yes"/"No" text and must become a 1/0 integer.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_raw(path: Path | str = config.DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and apply the cleaning steps described above.

    We raise a helpful error if the file is missing - friendly failure messages
    are an underrated mark of polish.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Download 'WA_Fn-UseC_-Telco-Customer-Churn.csv' from Kaggle "
            "(Telco Customer Churn) and save it there as telco_churn.csv."
        )

    df = pd.read_csv(path)

    # --- Clean TotalCharges --------------------------------------------------
    # `errors="coerce"` turns the 11 blank strings into NaN. Since those rows all
    # have tenure 0 (never billed), 0.0 is the semantically correct fill value.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # --- Encode the target ---------------------------------------------------
    # Map the "Yes"/"No" churn label to 1/0 and store it under the name our
    # config expects (config.TARGET == "churn").
    df[config.TARGET] = (df[config.RAW_TARGET] == "Yes").astype(int)
    df = df.drop(columns=[config.RAW_TARGET])

    return df


def split_features_target(df: pd.DataFrame):
    """Separate the model inputs (X) from the label (y).

    We drop the id column here so it can never leak into the model. Returning a
    plain (X, y) tuple keeps downstream code readable.
    """
    X = df.drop(columns=config.ID_COLUMNS + [config.TARGET])
    y = df[config.TARGET]
    return X, y


def get_train_test():
    """Load + clean data, then produce a *stratified* train/test split.

    Stratifying on the target keeps the churn rate identical in both splits,
    which matters for imbalanced problems - otherwise the test set's positive
    rate can drift and make metrics misleading.
    """
    df = load_raw()
    X, y = split_features_target(df)
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,  # <- preserves class balance across splits
    )
