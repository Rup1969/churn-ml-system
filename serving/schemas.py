"""Pydantic input/output contracts for the churn API."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Customer(BaseModel):
    # Reject unknown/misspelled fields instead of silently ignoring them
    model_config = ConfigDict(extra="forbid")

    customerID: str = Field(min_length=1, max_length=50)

    # Numeric fields: hard bounds reject impossible / extreme values
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    MonthlyCharges: float = Field(ge=0, le=1000)
    TotalCharges: Optional[float] = Field(
        default=None, ge=0, le=200_000,
        description="May be missing for new customers; imputed by the pipeline")
    SeniorCitizen: Literal[0, 1]

    # Categorical fields: free text (max 40 chars). Unseen values are allowed
    # and handled by the encoder (all-zero one-hot); the response flags them.
    gender: str = Field(min_length=1, max_length=40)
    Partner: str = Field(min_length=1, max_length=40)
    Dependents: str = Field(min_length=1, max_length=40)
    PhoneService: str = Field(min_length=1, max_length=40)
    MultipleLines: str = Field(min_length=1, max_length=40)
    InternetService: str = Field(min_length=1, max_length=40)
    OnlineSecurity: str = Field(min_length=1, max_length=40)
    OnlineBackup: str = Field(min_length=1, max_length=40)
    DeviceProtection: str = Field(min_length=1, max_length=40)
    TechSupport: str = Field(min_length=1, max_length=40)
    StreamingTV: str = Field(min_length=1, max_length=40)
    StreamingMovies: str = Field(min_length=1, max_length=40)
    Contract: str = Field(min_length=1, max_length=40)
    PaperlessBilling: str = Field(min_length=1, max_length=40)
    PaymentMethod: str = Field(min_length=1, max_length=40)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    customerID: str
    churn_probability: float
    churn_prediction: int          # 1 = likely to churn -> retention action
    warnings: list[str] = []


class PredictResponse(BaseModel):
    model_used: str                # "primary" or "fallback_baseline"
    model_version: str
    threshold: float
    n_records: int
    latency_ms: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    primary_model_loaded: bool
    fallback_model_loaded: bool
    model_name: str
    model_version: str
