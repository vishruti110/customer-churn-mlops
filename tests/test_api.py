"""
test_api.py
===========
Tests the FastAPI endpoints using Starlette's TestClient (no server needed).

These tests require a trained model on disk. If it's missing, they are skipped
rather than failed - so `pytest` works both before and after `make train`.
"""

import pytest
from fastapi.testclient import TestClient

from api.app import app
from src import config

client = TestClient(app)

# Skip the prediction tests if the model hasn't been trained yet.
model_required = pytest.mark.skipif(
    not config.MODEL_PATH.exists(),
    reason="trained model not found - run `python -m src.train` first",
)

VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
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
    "tenure": 3,
    "MonthlyCharges": 89.9,
    "TotalCharges": 270.0,
}


def test_health_endpoint():
    """Health check should always return 200 - no model required."""
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_rejects_invalid_category():
    """Pydantic must reject an out-of-vocabulary contract type with a 422."""
    bad = dict(VALID_CUSTOMER, Contract="Quarterly")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422  # validation error, never reaches the model


@model_required
def test_predict_returns_valid_probability():
    """A valid request returns a probability in [0, 1] and a 0/1 label."""
    r = client.post("/predict", json=VALID_CUSTOMER)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["risk_band"] in ("Low", "Medium", "High")


@model_required
def test_high_risk_customer_scores_higher_than_low_risk():
    """Sanity check the model learned the signal: a brand-new month-to-month
    fibre customer should score higher than a long-tenured two-year contract."""
    low_risk = dict(
        VALID_CUSTOMER,
        Contract="Two year",
        tenure=70,
        InternetService="DSL",
        OnlineSecurity="Yes",
        TechSupport="Yes",
        PaymentMethod="Credit card (automatic)",
        MonthlyCharges=45.0,
    )
    high = client.post("/predict", json=VALID_CUSTOMER).json()["churn_probability"]
    low = client.post("/predict", json=low_risk).json()["churn_probability"]
    assert high > low
