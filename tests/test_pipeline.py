"""
test_pipeline.py
================
Tests for preprocessing + a quick end-to-end training sanity check on the real
data. We use a simple, fast model here so the suite stays quick.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_raw, split_features_target
from src.features import build_preprocessor


def _xy():
    df = load_raw()
    return split_features_target(df)


def test_preprocessor_outputs_clean_numeric_matrix():
    """After fit_transform, the output must be all-numeric and finite - i.e.
    ready to feed any estimator (no leftover strings or NaNs)."""
    X, _ = _xy()
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)
    assert Xt.shape[0] == len(X)
    assert np.isfinite(Xt).all(), "preprocessed matrix contains NaN/inf"


def test_preprocessor_handles_unknown_category():
    """A category unseen at fit time must not crash transform (handle_unknown)."""
    X, _ = _xy()
    pre = build_preprocessor()
    pre.fit(X)
    X_novel = X.head(5).copy()
    X_novel["PaymentMethod"] = "Crypto wallet"  # never seen during fit
    Xt = pre.transform(X_novel)  # should NOT raise
    assert Xt.shape[0] == 5


def test_model_beats_baseline():
    """A simple model on the real data must comfortably beat chance.

    Telco churn is a well-studied problem where logistic regression reaches
    ~0.84 AUC, so anything above 0.78 confirms the pipeline is wired correctly."""
    X, y = _xy()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=config.RANDOM_STATE, stratify=y
    )
    pre = build_preprocessor()
    X_tr_t = pre.fit_transform(X_tr)
    X_te_t = pre.transform(X_te)

    clf = LogisticRegression(max_iter=1000).fit(X_tr_t, y_tr)
    proba = clf.predict_proba(X_te_t)[:, 1]
    auc = roc_auc_score(y_te, proba)
    assert auc > 0.78, f"model underperformed: AUC={auc:.3f}"
