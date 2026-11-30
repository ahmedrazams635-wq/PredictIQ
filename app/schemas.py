"""Pydantic request/response schemas for the PredictIQ API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CustomerRecord(BaseModel):
    """A single customer record to score for churn risk."""

    tenure_months: int = Field(..., ge=0, le=200, description="Months as a customer")
    contract_type: Literal["Month-to-month", "One year", "Two year"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    paperless_billing: Literal["Yes", "No"]
    senior_citizen: Literal[0, 1]
    partner: Literal["Yes", "No"]
    dependents: Literal["Yes", "No"]
    tech_support: Literal["Yes", "No"]
    online_security: Literal["Yes", "No"]
    streaming_tv: Literal["Yes", "No"]
    monthly_charges: float = Field(..., ge=0, le=1000)
    total_charges: float = Field(..., ge=0)
    num_support_calls: int = Field(..., ge=0, le=100)
    avg_monthly_gb_usage: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure_months": 4,
                "contract_type": "Month-to-month",
                "internet_service": "Fiber optic",
                "payment_method": "Electronic check",
                "paperless_billing": "Yes",
                "senior_citizen": 0,
                "partner": "No",
                "dependents": "No",
                "tech_support": "No",
                "online_security": "No",
                "streaming_tv": "Yes",
                "monthly_charges": 85.70,
                "total_charges": 420.50,
                "num_support_calls": 4,
                "avg_monthly_gb_usage": 22.5,
            }
        }
    }


class BatchPredictionRequest(BaseModel):
    records: list[CustomerRecord]


class PredictionResponse(BaseModel):
    prediction: int
    predicted_label: str
    churn_probability: float | None = None


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    selected_model: str | None = None


class ModelInfoResponse(BaseModel):
    selected_model: str
    selection_metric: str
    metrics: dict
    best_params: dict
    train_size: int
    test_size: int
    features: list[str]
