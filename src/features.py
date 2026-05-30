"""
features.py
===========
Builds the preprocessing pipeline: the transformations applied to raw columns
before they reach a model.

KEY IDEA - leakage-free preprocessing
-------------------------------------
All preprocessing (scaling, encoding) is wrapped in a scikit-learn
`ColumnTransformer` and later bolted onto the estimator inside a single
`Pipeline`. This guarantees the scaler/encoder are fit ONLY on training folds
during cross-validation - never on the test data - which prevents the classic
"data leakage" bug that silently inflates scores.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer that prepares features for modelling."""

    # Numeric pipeline: fill any missing values with the median (robust to
    # outliers), then standardise to mean 0 / std 1. Scaling helps distance- and
    # gradient-based models converge; tree models ignore it harmlessly.
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    # Categorical pipeline: fill missing with the most frequent category, then
    # one-hot encode. `handle_unknown="ignore"` means a category unseen during
    # training (e.g. a brand-new payment method hitting the API) won't crash -
    # it just encodes as all-zeros.
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    # Route each column group to its matching pipeline. Anything not listed is
    # dropped (remainder="drop" is the default), a safe explicit contract.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, config.NUMERIC_FEATURES),
            ("cat", categorical_pipeline, config.CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Recover human-readable feature names after one-hot expansion.

    A fitted ColumnTransformer can tell us what each output column means, which
    we need to label SHAP plots and feature-importance charts.
    """
    return list(preprocessor.get_feature_names_out())
