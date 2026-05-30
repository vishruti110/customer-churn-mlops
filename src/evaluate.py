"""
evaluate.py
===========
Loads the trained pipeline and produces a full evaluation report: metrics,
a confusion matrix, an ROC curve, a precision-recall curve, and a SHAP-based
explainability plot. All figures are written to reports/ so they can be embedded
in the README or a slide deck.

Why these specific plots?
  - Confusion matrix  : shows the real-world cost (false negatives = missed churners).
  - ROC curve         : threshold-independent ranking quality.
  - PR curve          : the honest view for imbalanced data (focuses on positives).
  - SHAP summary      : *why* the model decides - turns a black box into insight.
"""

from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")  # non-interactive backend so it runs on headless servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)

from . import config
from .data import get_train_test


def _load_pipeline():
    """Load the persisted pipeline, with a helpful error if it's missing."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {config.MODEL_PATH}. Run:  python -m src.train"
        )
    return joblib.load(config.MODEL_PATH)


def evaluate() -> None:
    config.REPORT_DIR.mkdir(exist_ok=True)
    pipeline = _load_pipeline()
    X_train, X_test, y_train, y_test = get_train_test()

    # Predicted probabilities + a default 0.5-threshold class prediction.
    proba = pipeline.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    # --- Text metrics --------------------------------------------------------
    auc = roc_auc_score(y_test, proba)
    print(f"Held-out ROC-AUC: {auc:.4f}\n")
    print("Classification report (threshold = 0.5):")
    print(classification_report(y_test, preds, target_names=["Stay", "Churn"]))

    # --- Confusion matrix ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["Stay", "Churn"], cmap="Blues", ax=ax
    )
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    # --- ROC curve -----------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")  # diagonal baseline
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "roc_curve.png", dpi=120)
    plt.close(fig)

    # --- Precision-Recall curve ---------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("Precision-Recall Curve")
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "pr_curve.png", dpi=120)
    plt.close(fig)

    # --- Permutation importance (always-on, model-agnostic explainability) ---
    _permutation_importance(pipeline, X_test, y_test)

    # --- SHAP explainability (bonus; best-effort across versions) ------------
    _shap_summary(pipeline, X_train, X_test)

    print(f"\nSaved evaluation plots to {config.REPORT_DIR}/")


def _permutation_importance(pipeline, X_test, y_test, n_repeats: int = 10) -> None:
    """Rank features by how much shuffling each one hurts test ROC-AUC.

    Permutation importance is model-agnostic and leakage-free: we take the
    already-fitted pipeline, randomly shuffle one raw column at a time, and
    measure how far AUC drops. A big drop => the model relied on that feature.
    Unlike built-in tree importances, this reflects performance on UNSEEN data
    and works with any estimator and any library version.
    """
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )

    # Sort features by mean importance for a clean horizontal bar chart.
    order = np.argsort(result.importances_mean)
    names = np.array(X_test.columns)[order]
    means = result.importances_mean[order]
    stds = result.importances_std[order]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names, means, xerr=stds, color="#4C72B0")
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
    ax.set_title("Permutation Feature Importance")
    fig.tight_layout()
    fig.savefig(config.REPORT_DIR / "permutation_importance.png", dpi=120)
    plt.close(fig)
    print("  Saved permutation importance plot.")


def _shap_summary(pipeline, X_train, X_test, max_display: int = 15) -> None:
    """Compute SHAP values for the XGBoost step and save a summary plot.

    SHAP (SHapley Additive exPlanations) assigns each feature a contribution to
    every individual prediction, grounded in cooperative game theory. The summary
    plot ranks features by overall impact and shows the direction of effect -
    e.g. we expect short tenure + month-to-month contract to push churn UP,
    which validates the signal we baked into the generator.
    """
    try:
        import shap
    except ImportError:
        print("shap not installed - skipping explainability plot.")
        return

    # The pipeline = preprocess -> smote -> model. To explain the model we must
    # feed it data in the SAME transformed space it was trained on. We grab the
    # fitted preprocessor and transform a sample of the test set.
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    # SHAP on big matrices is slow; a representative 1,000-row sample is plenty
    # for a stable summary plot.
    X_sample = preprocessor.transform(X_test)[:1000]
    feature_names = preprocessor.get_feature_names_out()

    # Computing SHAP values can be brittle across shap/xgboost version combos.
    # It is an *explainability extra*, not core to the model, so we make it
    # best-effort: if anything goes wrong we warn and carry on rather than
    # failing the whole evaluation report.
    try:
        # TreeExplainer is exact and fast for tree ensembles like XGBoost.
        # It works cleanly on the versions pinned in requirements.txt; some
        # newer xgboost/shap combos clash on `base_score` parsing, which we
        # catch below so the evaluation never fails because of an extra.
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception as exc:  # noqa: BLE001 - intentionally broad, see above
        print(
            f"  SHAP TreeExplainer unavailable for the installed versions ({exc}).\n"
            "  Install the pinned versions (xgboost<3, shap<0.46) to enable the "
            "SHAP summary plot. Skipping for now."
        )
        return

    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Feature Importance (impact on churn prediction)")
    plt.tight_layout()
    plt.savefig(config.REPORT_DIR / "shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved SHAP summary plot.")


if __name__ == "__main__":
    evaluate()
