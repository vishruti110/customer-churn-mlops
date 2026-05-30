"""
app.py
======
A FastAPI micro-service that serves churn predictions over HTTP.

Run it with:   uvicorn api.app:app --reload
Then open:     http://127.0.0.1:8000/docs   (interactive Swagger UI, auto-generated)

Design notes
------------
* Pydantic models define and VALIDATE the request schema. A bad request (e.g.
  contract="Quarterly") is rejected with a clear 422 error before it ever
  reaches the model - input validation is a production must-have.
* The heavy model load happens lazily and is cached (see src.predict), so the
  first request warms it up and the rest are fast.
"""

from __future__ import annotations

import json
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src import config
from src.predict import predict_batch

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Scores telco customers for churn risk using a trained XGBoost pipeline.",
    version="1.0.0",
)


class Customer(BaseModel):
    """Schema for a single customer, matching the real Telco dataset columns.

    `Literal` types restrict each categorical field to the exact values seen in
    the data, so the API self-documents and rejects bad input with a clear 422.
    The field names use the dataset's original column names so the payload maps
    one-to-one onto the model's expected input (no renaming = no train/serve skew).
    """

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    MonthlyCharges: float = Field(ge=0, description="Current monthly bill in USD")
    TotalCharges: float = Field(ge=0, description="Lifetime charges in USD")

    # An example payload shown in the Swagger docs - great developer experience.
    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class Prediction(BaseModel):
    """Schema for the response so consumers know exactly what they'll get back."""

    churn_probability: float
    churn_prediction: int
    risk_band: str


@app.get("/health")
def health() -> dict:
    """Liveness probe - lets load balancers / k8s know the service is up."""
    return {"status": "ok"}


@app.get("/model-info")
def model_info() -> dict:
    """Expose model provenance: when it was trained and how well it scored."""
    if config.METADATA_PATH.exists():
        return json.loads(config.METADATA_PATH.read_text())
    return {"detail": "Model metadata not found. Train the model first."}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    """Score a single customer.

    `customer.model_dump()` converts the validated Pydantic object into the plain
    dict our predict helper expects."""
    result = predict_batch([customer.model_dump()])[0]
    return Prediction(**result)


@app.post("/predict-batch", response_model=list[Prediction])
def predict_many(customers: list[Customer]) -> list[Prediction]:
    """Score many customers in one call - efficient for nightly CRM scoring jobs."""
    results = predict_batch([c.model_dump() for c in customers])
    return [Prediction(**r) for r in results]
