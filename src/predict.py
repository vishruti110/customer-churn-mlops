"""
predict.py
==========
A thin inference helper used by both the CLI and the FastAPI service. It loads
the trained pipeline once and exposes a simple `predict_one` / `predict_batch`
interface that accepts plain dictionaries of raw feature values.

Because the saved pipeline contains all preprocessing, callers never have to
know about scaling or one-hot encoding - they just pass raw customer attributes.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def _get_pipeline():
    """Load the model exactly once and cache it.

    `lru_cache` means repeated API calls reuse the same in-memory model instead
    of re-reading the .joblib file from disk every request - a simple, effective
    optimisation.
    """
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {config.MODEL_PATH}. Run:  python -m src.train"
        )
    return joblib.load(config.MODEL_PATH)


def predict_batch(records: list[dict]) -> list[dict]:
    """Score a list of customer dicts. Returns probability + label per record."""
    pipeline = _get_pipeline()
    # Build a DataFrame so column-name based preprocessing works. Missing columns
    # become NaN and are imputed by the pipeline; extra columns are ignored by
    # the ColumnTransformer's explicit column selection.
    df = pd.DataFrame(records)
    proba = pipeline.predict_proba(df)[:, 1]
    results = []
    for p in proba:
        results.append(
            {
                "churn_probability": round(float(p), 4),
                "churn_prediction": int(p >= 0.5),
                # A coarse risk band makes the output actionable for a CRM team.
                "risk_band": "High" if p >= 0.66 else "Medium" if p >= 0.33 else "Low",
            }
        )
    return results


def predict_one(record: dict) -> dict:
    """Convenience wrapper for scoring a single customer."""
    return predict_batch([record])[0]


if __name__ == "__main__":
    # Quick smoke test you can run from the CLI: a clearly high-risk customer
    # (brand-new, month-to-month, fibre optic, electronic check, no add-ons).
    example = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "tenure": 2,
        "MonthlyCharges": 95.5,
        "TotalCharges": 190.0,
    }
    print(predict_one(example))
