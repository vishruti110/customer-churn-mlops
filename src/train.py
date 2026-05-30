"""
train.py
========
Trains and compares several models, tunes the most promising one, and saves the
best end-to-end pipeline to disk.

Workflow
--------
1. Load a stratified train/test split.
2. Benchmark 3 candidate models with cross-validation (logistic regression,
   random forest, gradient boosting via XGBoost).
3. Take the strongest family and tune its hyper-parameters with a randomized
   search optimised for ROC-AUC.
4. Refit on the full training set, evaluate once on the held-out test set, and
   persist both the pipeline (.joblib) and its metadata (.json).

We optimise for ROC-AUC rather than raw accuracy because the classes are
imbalanced (~25% churn): a model that predicts "nobody churns" would score ~75%
accuracy while being useless. AUC measures ranking quality regardless of the
decision threshold.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from . import config
from .data import get_train_test
from .features import build_preprocessor


def _make_pipeline(estimator) -> ImbPipeline:
    """Glue preprocessing + SMOTE + an estimator into one object.

    We use imbalanced-learn's Pipeline (not sklearn's) because it knows to apply
    SMOTE *only during training folds* - oversampling the test fold would be
    cheating. SMOTE synthesises new minority-class (churn) examples so the model
    sees a more balanced signal without us throwing away majority-class data.
    """
    return ImbPipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("smote", SMOTE(random_state=config.RANDOM_STATE)),
            ("model", estimator),
        ]
    )


def benchmark_models(X_train, y_train) -> dict[str, float]:
    """Cross-validate a few model families and return mean AUC for each.

    This is the "which family should I invest in?" step. Cross-validation gives
    a more trustworthy estimate than a single split because it averages over 5
    different train/validation partitions.
    """
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=config.RANDOM_STATE, n_jobs=-1
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
        ),
    }

    scores: dict[str, float] = {}
    for name, estimator in candidates.items():
        pipe = _make_pipeline(estimator)
        # `cross_val_score` re-fits the *entire* pipeline on each fold, so SMOTE
        # and scaling are leakage-free by construction.
        cv_auc = cross_val_score(
            pipe, X_train, y_train,
            cv=config.CV_FOLDS, scoring="roc_auc", n_jobs=-1,
        )
        scores[name] = float(cv_auc.mean())
        print(f"  {name:22s} CV ROC-AUC = {cv_auc.mean():.4f} (+/- {cv_auc.std():.4f})")
    return scores


def tune_xgboost(X_train, y_train) -> ImbPipeline:
    """Randomized hyper-parameter search over the XGBoost pipeline.

    RandomizedSearchCV samples `n_iter` random combinations from the grid below.
    It is far cheaper than an exhaustive GridSearch and, in practice, finds
    near-optimal settings because good regions of the space are broad.

    Note the `model__` prefix: it tells the search to set parameters on the step
    named "model" inside the pipeline.
    """
    pipe = _make_pipeline(
        XGBClassifier(eval_metric="logloss", random_state=config.RANDOM_STATE)
    )

    param_distributions = {
        "model__n_estimators": [200, 300, 400, 600],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5],
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_distributions,
        n_iter=config.SEARCH_ITERS,  # random configs - a good speed/quality trade
        scoring="roc_auc",
        cv=config.CV_FOLDS,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"  Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"  Best params: {search.best_params_}")
    return search.best_estimator_


def main() -> None:
    print("Loading data...")
    X_train, X_test, y_train, y_test = get_train_test()
    print(f"  Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")
    print(f"  Train churn rate: {y_train.mean():.1%}")

    print("\nBenchmarking model families (5-fold CV)...")
    benchmark_models(X_train, y_train)

    print("\nTuning XGBoost (RandomizedSearchCV)...")
    best_pipeline = tune_xgboost(X_train, y_train)

    # Final, honest evaluation on data the model has NEVER seen.
    print("\nEvaluating on held-out test set...")
    test_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_proba)
    print(f"  Held-out test ROC-AUC: {test_auc:.4f}")

    # Persist the fitted pipeline. Because preprocessing lives *inside* it, the
    # saved object accepts raw DataFrames - the API never re-implements feature
    # engineering, eliminating train/serve skew.
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best_pipeline, config.MODEL_PATH)
    print(f"\nSaved pipeline -> {config.MODEL_PATH}")

    # Save metadata alongside the model for traceability / the API /model-info route.
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_roc_auc": round(test_auc, 4),
        "n_train_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "features": config.ALL_FEATURES,
        "model_type": "XGBClassifier (SMOTE + preprocessing pipeline)",
    }
    with open(config.METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata -> {config.METADATA_PATH}")


if __name__ == "__main__":
    main()
