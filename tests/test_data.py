"""
test_data.py
============
Unit tests for the real-data loader. These guard the cleaning logic that turns
the raw Kaggle CSV into model-ready data.
"""

import pandas as pd

from src import config
from src.data import load_raw, split_features_target


def test_loads_expected_schema():
    """The cleaned frame must contain every feature the pipeline expects plus
    the encoded target."""
    df = load_raw()
    assert len(df) == 7043  # the full Telco dataset
    for col in config.ALL_FEATURES + [config.TARGET]:
        assert col in df.columns, f"missing column: {col}"


def test_total_charges_is_numeric_and_clean():
    """The 11 blank TotalCharges values must be coerced and filled, leaving a
    fully numeric column with no missing values."""
    df = load_raw()
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 0


def test_target_is_binary():
    """Churn must be encoded to 0/1 integers (no leftover Yes/No strings)."""
    df = load_raw()
    assert set(df[config.TARGET].unique()) == {0, 1}
    # Sanity-check the known class balance (~26.5% churn).
    assert 0.20 < df[config.TARGET].mean() < 0.35


def test_id_column_is_not_a_feature():
    """customerID must be excluded from X so the model can't memorise rows."""
    df = load_raw()
    X, y = split_features_target(df)
    assert "customerID" not in X.columns
    assert config.TARGET not in X.columns
    assert len(X) == len(y)
